"""Check that each system gets the tokenizer it asks the shared helpers for.

The ASR, ST and S2T systems call the same ``train_sentencepiece`` with different
arguments. These tests run each ``train_tokenizer`` stage with the real
SentencePiece trainer and follow its output into the task that reads it.
"""

import copy

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from espnet2.text.sentencepiece_tokenizer import SentencepiecesTokenizer
from espnet2.text.token_id_converter import TokenIDConverter
from espnet3.systems.base import sentencepiece as shared
from espnet3.systems.esp2_asr.system import ASRSystem
from espnet3.systems.esp2_asr.task import ASRTask
from espnet3.systems.esp2_s2t.system import ESP2S2TSystem
from espnet3.systems.esp2_s2t.task import S2TTask
from espnet3.systems.esp2_st.system import ESP2STSystem
from espnet3.systems.esp2_st.task import STTask

spm = pytest.importorskip("sentencepiece")

MODEL_TYPES = ["bpe", "char", "unigram"]
VOCAB_SIZE = {"bpe": 45, "char": 32, "unigram": 40}
# The S2T model looks up <na>, and its preprocessor the timestamp symbols.
SYMBOLS = ["<na>", "<eng>", "<asr>", "<notimestamps>", "<0.00>", "<30.00>"]
ENGLISH = [
    "the quick brown fox jumps over the lazy dog",
    "pack my box with five dozen liquor jugs",
    "how vexingly quick daft zebras jump",
]
GERMAN = [
    "der schnelle braune fuchs springt über den faulen hund",
    "zwölf boxkämpfer jagen viktor quer über den großen deich",
]
S2T_TEXT = [f"<eng><asr><0.00>{line}<30.00>" for line in ENGLISH]
S2T_OPTIONS = {
    model_type: {
        "vocab_size": size + len(SYMBOLS),
        "user_defined_symbols": SYMBOLS,
    }
    for model_type, size in VOCAB_SIZE.items()
}
DEFAULT_TRAINER_OPTIONS = {
    "character_coverage": 1.0,
    "user_defined_symbols": [],
    "input_sentence_size": 100000000,
    "shuffle_input_sentence": True,
    "train_extremely_large_corpus": False,
}


@pytest.fixture(autouse=True)
def text_builder(tmp_path, monkeypatch):
    """Provide the text builders that the configs name, and an empty directory."""
    package = tmp_path / "package"
    package.mkdir()
    (package / "stage_text_builder.py").write_text(
        "def build(lines):\n    return list(lines)\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(package))
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    yield
    assert list(cwd.iterdir()) == [], "the stage wrote into the working directory"


@pytest.fixture
def trainer_calls(monkeypatch):
    """Record the arguments of each SentencePiece training and still run it."""
    calls = []
    train = shared.spm.SentencePieceTrainer.Train

    def record(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        return train(**kwargs)

    monkeypatch.setattr(shared.spm.SentencePieceTrainer, "Train", record)
    return calls


def _side(tmp_path, name, lines, model_type, **options):
    """Configure one SentencePiece model for the ST or S2T system."""
    return {
        "vocab_size": VOCAB_SIZE[model_type],
        "model_type": model_type,
        "save_path": str(tmp_path / name),
        "train_file": str(tmp_path / f"{name}.txt"),
        "text_builder": {"_target_": "stage_text_builder.build", "lines": lines},
        **options,
    }


def _asr(tmp_path, model_type="bpe", **options):
    tokenizer = _side(tmp_path, "asr", ENGLISH, model_type, **options)
    tokenizer["text_builder"] = {"func": "stage_text_builder.build", "lines": ENGLISH}
    return ASRSystem(training_config=_config(tmp_path, tokenizer))


def _st(tmp_path, model_type="bpe", tgt=None, src=None):
    tokenizer = {
        "tgt": {**_side(tmp_path, "tgt", GERMAN, model_type), **(tgt or {})},
        "src": {**_side(tmp_path, "src", ENGLISH, model_type), **(src or {})},
    }
    return ESP2STSystem(training_config=_config(tmp_path, tokenizer))


def _s2t(tmp_path, model_type="bpe", **options):
    options = {
        "nlsyms": SYMBOLS,
        "vocab_size": VOCAB_SIZE[model_type] + len(SYMBOLS),
        **options,
    }
    tokenizer = _side(tmp_path, "s2t", S2T_TEXT, model_type, **options)
    return ESP2S2TSystem(training_config=_config(tmp_path, tokenizer))


def _config(tmp_path, tokenizer):
    return OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "stats_dir": str(tmp_path / "stats"),
            "tokenizer": tokenizer,
        }
    )


BUILD = {"asr": _asr, "st": _st, "s2t": _s2t}
# Output directory of each model: symbols kept whole, symbols that end the list.
OUTPUTS = {
    "asr": {"asr": ([], ["<sos/eos>"])},
    "st": {"tgt": ([], ["<sos/eos>"]), "src": ([], ["<sos/eos>"])},
    "s2t": {"s2t": (SYMBOLS, ["<sos>", "<eos>", "<sop>"])},
}


def _snapshot(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def _expected_call(tmp_path, name, model_type, **options):
    return {
        "input": tmp_path / f"{name}.txt",
        "model_prefix": str(tmp_path / name / model_type),
        "model_type": model_type,
        "vocab_size": VOCAB_SIZE[model_type],
        **DEFAULT_TRAINER_OPTIONS,
        **options,
    }


# -------- config -> SentencePiece arguments --------


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_asr_trains_one_model(tmp_path, trainer_calls, model_type):
    _asr(tmp_path, model_type).train_tokenizer()

    assert trainer_calls == [_expected_call(tmp_path, "asr", model_type)]


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_st_trains_the_target_and_then_the_source(tmp_path, trainer_calls, model_type):
    _st(tmp_path, model_type).train_tokenizer()

    assert trainer_calls == [
        _expected_call(tmp_path, "tgt", model_type),
        _expected_call(tmp_path, "src", model_type),
    ]


def test_st_passes_each_side_its_own_options(tmp_path, trainer_calls):
    """One side's options must not reach the other, nor a later training."""
    system = _st(
        tmp_path,
        tgt={"vocab_size": 48, "user_defined_symbols": ["<laugh>"]},
        src={"model_type": "char", "vocab_size": 20, "character_coverage": 0.98},
    )
    system.train_tokenizer()

    assert trainer_calls == [
        _expected_call(
            tmp_path, "tgt", "bpe", vocab_size=48, user_defined_symbols=["<laugh>"]
        ),
        _expected_call(tmp_path, "src", "char", vocab_size=20, character_coverage=0.98),
    ]


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_s2t_reserves_its_symbols(tmp_path, trainer_calls, model_type):
    _s2t(tmp_path, model_type).train_tokenizer()

    assert trainer_calls == [
        _expected_call(tmp_path, "s2t", model_type, **S2T_OPTIONS[model_type])
    ]


def test_s2t_passes_its_large_corpus_options(tmp_path, trainer_calls):
    options = {
        "character_coverage": 0.99,
        "input_sentence_size": 1000,
        "shuffle_input_sentence": False,
        "train_extremely_large_corpus": True,
    }
    _s2t(tmp_path, "unigram", **options).train_tokenizer()

    assert trainer_calls == [
        _expected_call(
            tmp_path, "s2t", "unigram", **{**S2T_OPTIONS["unigram"], **options}
        )
    ]


# -------- output files --------


@pytest.mark.parametrize("model_type", MODEL_TYPES)
@pytest.mark.parametrize("name", sorted(BUILD))
def test_token_list_matches_the_trained_model(tmp_path, name, model_type):
    BUILD[name](tmp_path, model_type).train_tokenizer()

    for directory, (symbols, end_symbols) in OUTPUTS[name].items():
        output = tmp_path / directory
        assert sorted(_snapshot(output)) == sorted(
            [f"{model_type}.model", f"{model_type}.vocab", "tokens.txt"]
        )
        model = spm.SentencePieceProcessor(
            model_file=str(output / f"{model_type}.model")
        )
        pieces = [model.id_to_piece(i) for i in range(len(model))]
        assert pieces[:3] == ["<unk>", "<s>", "</s>"]
        # The tasks read the list by line, so a last line without a newline or
        # an extra empty line would change the vocabulary.
        expected = ["<blank>", "<unk>", *pieces[3:], *end_symbols]
        text = (output / "tokens.txt").read_text(encoding="utf-8")
        assert text == "".join(f"{token}\n" for token in expected)
        assert len(set(expected)) == len(expected)
        assert set(symbols) <= set(expected)


@pytest.mark.parametrize("order", [("asr", "s2t", "st"), ("s2t", "st", "asr")])
def test_systems_do_not_affect_each_other(tmp_path, order):
    """S2T's end symbols must stay out of ASR and ST in the same process."""
    for name in order:
        BUILD[name](tmp_path).train_tokenizer()

    for outputs in OUTPUTS.values():
        for directory, (_, end_symbols) in outputs.items():
            tokens = (tmp_path / directory / "tokens.txt").read_text(encoding="utf-8")
            found = [
                token
                for token in tokens.splitlines()
                if token in ("<sos/eos>", "<sos>", "<eos>", "<sop>")
            ]
            assert found == end_symbols


# -------- rerun and leftover files --------


@pytest.mark.parametrize("name", sorted(BUILD))
def test_rerun_keeps_a_finished_tokenizer(tmp_path, trainer_calls, name):
    system = BUILD[name](tmp_path)
    system.train_tokenizer()
    before = {d: _snapshot(tmp_path / d) for d in OUTPUTS[name]}
    trainer_calls.clear()

    assert system._has_tokenizer()
    system.train_tokenizer()

    assert trainer_calls == []
    assert {d: _snapshot(tmp_path / d) for d in OUTPUTS[name]} == before


def test_st_trains_only_the_missing_side(tmp_path, trainer_calls):
    system = _st(tmp_path)
    system.train_tokenizer()
    target = _snapshot(tmp_path / "tgt")
    for path in (tmp_path / "src").iterdir():
        path.unlink()
    trainer_calls.clear()

    assert not system._has_tokenizer()
    system.train_tokenizer()

    assert trainer_calls == [_expected_call(tmp_path, "src", "bpe")]
    assert _snapshot(tmp_path / "tgt") == target
    assert system._has_tokenizer()


@pytest.mark.parametrize(
    "name, directory, leftover",
    [
        ("asr", "asr", "bpe.model"),
        ("asr", "asr", "bpe.vocab"),
        ("st", "tgt", "bpe.model"),
        ("st", "src", "bpe.vocab"),
        ("s2t", "s2t", "bpe.model"),
        ("s2t", "s2t", "bpe.vocab"),
    ],
)
def test_leftover_output_is_reported_and_kept(
    tmp_path, trainer_calls, name, directory, leftover
):
    """An interrupted run leaves part of the output; name it, do not replace it."""
    path = tmp_path / directory / leftover
    path.parent.mkdir()
    path.write_bytes(b"leftover")

    with pytest.raises(FileExistsError, match=leftover):
        BUILD[name](tmp_path).train_tokenizer()

    assert _snapshot(path.parent) == {leftover: b"leftover"}
    assert all(
        call["model_prefix"] != str(path.with_suffix("")) for call in trainer_calls
    )


# -------- the tasks that read the output --------


def _task_args(task, tmp_path, name, *options):
    small = "attention_heads: 2, linear_units: 4, num_blocks: 1"
    output = tmp_path / name
    return task.get_parser().parse_args(
        ["--token_list", str(output / "tokens.txt")]
        + ["--bpemodel", str(output / "bpe.model"), "--token_type", "bpe"]
        + ["--output_dir", str(tmp_path / "exp"), "--input_size", "20"]
        + ["--encoder", "transformer", "--encoder_conf", f"{{output_size: 4, {small}}}"]
        + ["--decoder", "transformer", "--decoder_conf", f"{{{small}}}"]
        + list(options)
    )


def _tokens(directory):
    return (directory / "tokens.txt").read_text(encoding="utf-8").splitlines()


def _decode(directory, ids):
    tokens = [_tokens(directory)[i] for i in ids]
    assert "<unk>" not in tokens
    return SentencepiecesTokenizer(directory / "bpe.model").tokens2text(tokens)


def test_asr_task_reads_the_tokenizer(tmp_path):
    _asr(tmp_path).train_tokenizer()
    args = _task_args(ASRTask, tmp_path, "asr")
    tokens = _tokens(tmp_path / "asr")

    data = ASRTask.build_preprocess_fn(args, False)("utt", {"text": ENGLISH[0]})
    assert _decode(tmp_path / "asr", data["text"]) == ENGLISH[0]

    model = ASRTask.build_model(args)
    assert model.vocab_size == len(tokens)
    assert model.blank_id == tokens.index("<blank>") == 0
    assert model.sos == model.eos == tokens.index("<sos/eos>") == len(tokens) - 1


def test_st_task_reads_both_tokenizers(tmp_path):
    system = _st(tmp_path, src={"vocab_size": 40})
    system.train_tokenizer()
    src = tmp_path / "src"
    args = _task_args(
        STTask,
        tmp_path,
        "tgt",
        *("--src_token_list", str(src / "tokens.txt"), "--src_token_type", "bpe"),
        *("--src_bpemodel", str(src / "bpe.model")),
        *("--extra_asr_decoder", "transformer"),
        *("--extra_asr_decoder_conf", "{attention_heads: 2, linear_units: 4}"),
        *("--model_conf", "{asr_weight: 0.3, mtlalpha: 0.5}"),
    )
    target, source = _tokens(tmp_path / "tgt"), _tokens(src)
    assert len(target) != len(source)

    data = STTask.build_preprocess_fn(args, False)(
        "utt", {"text": GERMAN[0], "src_text": ENGLISH[0]}
    )
    assert _decode(tmp_path / "tgt", data["text"]) == GERMAN[0]
    assert _decode(src, data["src_text"]) == ENGLISH[0]

    model = STTask.build_model(args)
    assert model.sos == model.eos == target.index("<sos/eos>") == len(target) - 1
    assert model.vocab_size == system._vocab_size("tgt") == len(target)
    assert model.src_vocab_size == system._vocab_size("src") == len(source)
    assert model.src_sos == model.src_eos == len(source) - 1


def test_s2t_task_reads_the_tokenizer(tmp_path):
    system = _s2t(tmp_path)
    system.train_tokenizer()
    args = _task_args(S2TTask, tmp_path, "s2t")
    tokens = _tokens(tmp_path / "s2t")

    data = S2TTask.build_preprocess_fn(args, False)(
        "utt", {"text": S2T_TEXT[0], "text_prev": "<na>", "text_ctc": ENGLISH[0]}
    )
    assert _decode(tmp_path / "s2t", data["text"]) == S2T_TEXT[0]
    assert _decode(tmp_path / "s2t", data["text_ctc"]) == ENGLISH[0]
    ids = list(data["text"])
    for symbol in ("<eng>", "<asr>", "<0.00>", "<30.00>"):
        assert ids.count(tokens.index(symbol)) == 1

    model = S2TTask.build_model(args)
    assert model.vocab_size == system._vocab_size() == len(tokens)
    assert model.blank_id == 0
    assert [model.sos, model.eos, model.sop] == [
        len(tokens) - 3,
        len(tokens) - 2,
        len(tokens) - 1,
    ]
    assert model.na == tokens.index("<na>")


# -------- adding tokens to a trained tokenizer --------


@pytest.mark.parametrize("insert_after", [None, "<unk>"])
@pytest.mark.parametrize("name", sorted(BUILD))
def test_added_tokens_keep_the_trained_vocabulary(tmp_path, name, insert_after):
    """Every trained token, end symbols included, keeps its embedding row."""
    BUILD[name](tmp_path).train_tokenizer()

    for directory in OUTPUTS[name]:
        output = tmp_path / directory
        tokens = _tokens(output)
        embedding = torch.nn.Embedding(len(tokens), 4)
        tokenizer, converter, expanded = shared.add_special_tokens(
            SentencepiecesTokenizer(output / "bpe.model"),
            TokenIDConverter(output / "tokens.txt", "<unk>"),
            embedding,
            ["<intent>", "<my▁tag>"],
            insert_after=insert_after,
        )

        added = 2 if insert_after else len(tokens)
        assert converter.tokens2ids(["<intent>", "<my▁tag>"]) == [added, added + 1]
        np.testing.assert_array_equal(
            expanded.weight[converter.tokens2ids(tokens)].detach().numpy(),
            embedding.weight.detach().numpy(),
        )
        line = GERMAN[0] if directory == "tgt" else ENGLISH[0]
        plain = SentencepiecesTokenizer(output / "bpe.model").text2tokens(line)
        assert tokenizer.text2tokens(line) == plain
        encoded = tokenizer.text2tokens(f"<intent>{line} <my tag>")
        assert encoded.count("<intent>") == encoded.count("<my▁tag>") == 1
        assert tokenizer.tokens2text(encoded) == f"<intent>{line} <my tag>"
