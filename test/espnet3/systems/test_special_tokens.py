"""Test special tokens in the ESPnet3 SentencePiece helpers."""

from importlib import import_module

import pytest
import torch

from espnet2.text.sentencepiece_tokenizer import SentencepiecesTokenizer
from espnet2.text.token_id_converter import TokenIDConverter


@pytest.mark.parametrize("system", ["esp2_asr", "esp2_st", "esp2_s2t"])
@pytest.mark.parametrize("model_type", ["bpe", "char"])
def test_special_tokens_survive_encoding(tmp_path, system, model_type):
    spm = pytest.importorskip("sentencepiece")
    module = import_module(f"espnet3.systems.{system}.src.tokenizers.sentencepiece")
    prefix = tmp_path / "text"
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["play a song", "speaker intent"]),
        model_prefix=str(prefix),
        model_type=model_type,
        vocab_size=24,
        hard_vocab_limit=False,
    )
    path = prefix.with_suffix(".model")
    original = spm.SentencePieceProcessor(model_file=str(path))
    pieces = [original.id_to_piece(i) for i in range(len(original))]
    converter = TokenIDConverter(pieces, "<unk>")
    tags = ["<intent>", "<speaker>"]
    tokenizer, updated, _ = module.add_special_tokens(
        SentencepiecesTokenizer(path),
        converter,
        torch.nn.Embedding(len(pieces), 4),
        tags,
        insert_after="<unk>",
    )

    text = "<intent><speaker>play a song"
    tokens = tokenizer.text2tokens(text)
    assert all(tokens.count(tag) == 1 for tag in tags)
    assert tokenizer.tokens2text(tokens) == text
    assert updated.tokens2ids(tags) == [1, 2]
    # SentencePiece IDs are independent of ESPnet's token list.
    expanded = spm.SentencePieceProcessor(model_file=tokenizer.model)
    assert [expanded.id_to_piece(i) for i in range(len(original))] == pieces
    assert expanded.encode("play a song") == original.encode("play a song")


def test_duplicate_special_token_is_rejected(tmp_path):
    module = import_module("espnet3.systems.esp2_asr.src.tokenizers.sentencepiece")
    with pytest.raises(RuntimeError, match="<intent>.*duplicated"):
        module.add_special_tokens(
            SentencepiecesTokenizer(tmp_path / "unused.model"),
            TokenIDConverter(["<unk>"], "<unk>"),
            torch.nn.Embedding(1, 4),
            ["<intent>", "<intent>"],
        )


@pytest.mark.parametrize("system", ["esp2_asr", "esp2_st", "esp2_s2t"])
@pytest.mark.parametrize("token", ["<s>", "</s>"])
def test_control_piece_name_is_rejected(tmp_path, system, token):
    spm = pytest.importorskip("sentencepiece")
    module = import_module(f"espnet3.systems.{system}.src.tokenizers.sentencepiece")
    prefix = tmp_path / "text"
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["play a song", "speaker intent"]),
        model_prefix=str(prefix),
        model_type="bpe",
        vocab_size=24,
        hard_vocab_limit=False,
    )
    # ESPnet token lists leave out <s> and </s>, so the converter lacks them.
    with pytest.raises(ValueError, match="control pieces"):
        module.add_special_tokens(
            SentencepiecesTokenizer(prefix.with_suffix(".model")),
            TokenIDConverter(["<blank>", "<unk>"], "<unk>"),
            torch.nn.Embedding(2, 4),
            [token],
        )
    assert not (tmp_path / "text_sp.model").exists()


@pytest.mark.parametrize("system", ["esp2_asr", "esp2_st", "esp2_s2t"])
@pytest.mark.parametrize("model_type", ["bpe", "char"])
def test_special_token_with_space(tmp_path, system, model_type):
    spm = pytest.importorskip("sentencepiece")
    module = import_module(f"espnet3.systems.{system}.src.tokenizers.sentencepiece")
    prefix = tmp_path / "text"
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["play a song", "speaker intent"]),
        model_prefix=str(prefix),
        model_type=model_type,
        vocab_size=24,
        hard_vocab_limit=False,
    )
    args = (
        SentencepiecesTokenizer(prefix.with_suffix(".model")),
        TokenIDConverter(["<blank>", "<unk>"], "<unk>"),
        torch.nn.Embedding(2, 4),
    )
    with pytest.raises(ValueError, match="<my▁tag>"):
        module.add_special_tokens(*args, ["<my tag>"])
    assert not (tmp_path / "text_sp.model").exists()

    # The suggested name matches the tag written with a space.
    tokenizer, converter, _ = module.add_special_tokens(*args, ["<my▁tag>"])
    text = "play <my tag> a song"
    tokens = tokenizer.text2tokens(text)
    assert tokens.count("<my▁tag>") == 1
    assert tokenizer.tokens2text(tokens) == text
    assert converter.tokens2ids(["<my▁tag>"]) == [2]
