"""Tests for the SentencePiece utilities shared by the ASR, ST and S2T systems."""

from importlib import import_module
from pathlib import Path

import pytest
import torch

from espnet2.text.sentencepiece_tokenizer import SentencepiecesTokenizer
from espnet2.text.token_id_converter import TokenIDConverter
from espnet3.systems.base import sentencepiece as shared

END_SYMBOLS = {
    "esp2_asr": ["<sos/eos>"],
    "esp2_st": ["<sos/eos>"],
    "esp2_s2t": ["<sos>", "<eos>", "<sop>"],
}


@pytest.fixture(params=sorted(END_SYMBOLS))
def system(request):
    """Name each system that uses the shared utilities."""
    return request.param


@pytest.fixture
def module(system):
    """Import the utilities from the path that the system uses."""
    return import_module(f"espnet3.systems.{system}.src.tokenizers.sentencepiece")


def _test_data_dir():
    """Return the shared sentencepiece test data directory."""
    return Path(__file__).parents[4] / "test_utils" / "espnet3" / "sentencepiece_model"


def test_systems_use_the_shared_functions(module):
    """Keep one implementation behind the three import paths."""
    assert module.add_special_tokens is shared.add_special_tokens
    assert module.prepare_sentences is shared.prepare_sentences
    train = module.train_sentencepiece
    assert getattr(train, "func", train) is shared.train_sentencepiece


def test_prepare_sentences_joins_dump_files(tmp_path, module):
    """Ensure prepare_sentences concatenates dump files into train.txt."""
    data_dir = _test_data_dir()
    output_dir = tmp_path / "spm"
    module.prepare_sentences(
        [data_dir / "dump1.txt", data_dir / "dump2.txt"],
        output_dir,
    )

    train_txt = output_dir / "train.txt"
    assert train_txt.is_file()
    assert train_txt.read_text(encoding="utf-8") == (
        "hello world\nthis is a test\nespnet3 sentencepiece"
    )


@pytest.mark.parametrize("as_type", [str, Path])
def test_prepare_sentences_accepts_one_file(tmp_path, module, as_type):
    """Read a single path, drop the utterance ids and the listed characters."""
    dump = tmp_path / "text"
    dump.write_text("utt1 hello, world!\nutt2 a  b\n", encoding="utf-8")

    module.prepare_sentences(as_type(dump), as_type(tmp_path / "out"), ",!")

    text = (tmp_path / "out" / "train.txt").read_text(encoding="utf-8")
    assert text == "hello world\na  b"


def test_train_sentencepiece_and_add_special_tokens(
    tmp_path, monkeypatch, system, module
):
    """Ensure training outputs model/tokens and adding specials updates artifacts."""
    pytest.importorskip("sentencepiece")
    data_dir = _test_data_dir()
    output_dir = tmp_path / "model"

    monkeypatch.chdir(tmp_path)
    for name in ("char.model", "char.vocab"):
        Path(name).write_bytes(b"unrelated")
    text = (data_dir / "train.txt").read_text(encoding="utf-8").replace("\n", "")
    vocab_size = len(set(text))
    module.train_sentencepiece(
        data_dir / "train.txt",
        output_dir,
        vocab_size=vocab_size + 3,
        model_type="char",
    )

    model_path = output_dir / "char.model"
    tokens_path = output_dir / "tokens.txt"
    for name in ("char.model", "char.vocab"):
        assert Path(name).read_bytes() == b"unrelated"
        assert (output_dir / name).is_file()
    assert tokens_path.is_file()

    tokens = tokens_path.read_text(encoding="utf-8").splitlines()
    assert tokens[0] == "<blank>"
    assert tokens[1] == "<unk>"
    assert tokens_path.read_text(encoding="utf-8").endswith("\n")
    spm = import_module("sentencepiece")
    learned = spm.SentencePieceProcessor(model_file=str(model_path))
    pieces = [learned.id_to_piece(i) for i in range(3, len(learned))]
    assert tokens[2:] == pieces + END_SYMBOLS[system]

    tokenizer = SentencepiecesTokenizer(model_path)
    converter = TokenIDConverter(tokens, "<unk>")
    embedding = torch.nn.Embedding(len(tokens), 4)

    new_tokenizer, new_converter, new_embedding = module.add_special_tokens(
        tokenizer,
        converter,
        embedding,
        ["<intent>", "<speaker>"],
        insert_after="<unk>",
    )

    assert new_tokenizer.model.endswith("_sp.model")
    assert Path(new_tokenizer.model).is_file()
    assert new_embedding.num_embeddings == len(tokens) + 2
    insert_at = new_converter.token_list.index("<unk>") + 1
    assert new_converter.token_list[insert_at : insert_at + 2] == [
        "<intent>",
        "<speaker>",
    ]

    new_tokenizer2, new_converter2, new_embedding2 = module.add_special_tokens(
        tokenizer,
        converter,
        embedding,
        ["<domain>"],
    )
    assert new_embedding2.num_embeddings == len(tokens) + 1
    assert new_converter2.token_list[-1] == "<domain>"


def test_train_sentencepiece_preserves_existing_vocabulary(
    tmp_path, monkeypatch, module
):
    """Reject a conflicting vocabulary before writing a new model."""
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "model"
    output.mkdir()
    vocab = output / "char.vocab"
    vocab.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="char.vocab"):
        module.train_sentencepiece(
            _test_data_dir() / "train.txt", output, model_type="char"
        )
    assert vocab.read_bytes() == b"existing"
    assert not (output / "char.model").exists()
