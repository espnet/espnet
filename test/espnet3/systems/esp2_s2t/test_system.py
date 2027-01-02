"""Tests for espnet3/systems/esp2_s2t/system.py."""

import ast
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

pytest.importorskip("lightning")

import espnet3.systems.esp2_s2t.system as sysmod  # noqa: E402
from espnet3.systems.esp2_s2t.system import ESP2S2TSystem  # noqa: E402


class _RecordingTrainer:
    def __init__(self):
        self.collect_stats_calls = 0

    def collect_stats(self):
        self.collect_stats_calls += 1


def _collect_stats_system(tmp_path, monkeypatch, normalize=None, normalize_conf=None):
    """Build a system whose collect_stats records the config it would train on."""
    config = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "token_list_path": str(tmp_path / "tokens.txt"),
            "model": {
                "normalize": normalize,
                "normalize_conf": normalize_conf,
                "token_list": "${token_list_path}",
            },
        }
    )
    system = ESP2S2TSystem(training_config=config)
    trainer = _RecordingTrainer()
    seen = []

    def fake_build_trainer(cfg):
        seen.append(cfg)
        return trainer

    monkeypatch.setattr(sysmod, "_build_trainer", fake_build_trainer)
    monkeypatch.setattr(sysmod, "_ensure_directories", lambda cfg: None)
    return system, trainer, seen


def test_collect_stats_delegates_to_the_trainer(tmp_path, monkeypatch):
    system, trainer, seen = _collect_stats_system(tmp_path, monkeypatch)
    system.collect_stats()

    assert trainer.collect_stats_calls == 1
    # The trainer detaches the model subtree before instantiating it.
    assert OmegaConf.create(seen[0].model).token_list == str(tmp_path / "tokens.txt")
    assert seen == [system.stage_configs["collect_stats"]]


def test_collect_stats_preserves_a_null_normalize(tmp_path, monkeypatch):
    """collect_stats passes `model.normalize: null` to the task builder unchanged.

    espnet2.tasks.s2t declares normalize with the default "utterance_mvn". If the
    key were dropped, that default would be used, and the model would get a
    normalizer. A recipe that fine-tunes Whisper disables normalization, because
    the encoder already expects its own log-mel scaling. An added normalizer would
    change the input distribution without any error.
    """
    system, _, seen = _collect_stats_system(tmp_path, monkeypatch)
    system.collect_stats()

    model_cfg = seen[0].model
    assert "normalize" in model_cfg
    assert model_cfg.normalize is None
    assert "normalize_conf" in model_cfg
    assert model_cfg.normalize_conf is None


def test_collect_stats_builds_without_a_stats_backed_normalizer(tmp_path, monkeypatch):
    """global_mvn loads the stats file this stage writes, so it is not built here.

    The training config keeps ``global_mvn`` for the train stage.
    """
    system, trainer, seen = _collect_stats_system(
        tmp_path,
        monkeypatch,
        normalize="global_mvn",
        normalize_conf={"stats_file": "feats_stats.npz"},
    )
    system.collect_stats()

    assert trainer.collect_stats_calls == 1
    assert seen[0].model.normalize is None
    assert "normalize_conf" not in seen[0].model
    for config in (system.stage_configs["collect_stats"], system.training_config):
        assert config.model.normalize == "global_mvn"
        assert config.model.normalize_conf.stats_file == "feats_stats.npz"


def test_stages_without_a_tokenizer_block_do_nothing(tmp_path, monkeypatch):
    """A checkpoint with its own vocabulary, such as Whisper, has no tokenizer."""
    system, trainer, seen = _collect_stats_system(tmp_path, monkeypatch)
    system.train_tokenizer()
    system.collect_stats()

    assert not (tmp_path / "data").exists()
    assert trainer.collect_stats_calls == 1


# -------- train_tokenizer and token shapes --------

REPO_ROOT = Path(__file__).resolve().parents[4]
SYSTEM_SOURCE = REPO_ROOT / "espnet3" / "systems" / "esp2_s2t" / "system.py"


def _config(tmp_path: Path, **tokenizer):
    base = dict(
        vocab_size=100,
        model_type="bpe",
        save_path=str(tmp_path / "bpe"),
        nlsyms=["<na>", "<nospeech>", "<eng>", "<asr>"],
    )
    base.update(tokenizer)
    return OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "data_dir": str(tmp_path / "data"),
            "tokenizer": base,
        }
    )


def test_package_does_not_depend_on_other_system_packages():
    """It must stand alone; only base and its own tokenizers are allowed."""
    tree = ast.parse(SYSTEM_SOURCE.read_text(encoding="utf-8"))
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
        elif isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
    foreign = [
        module
        for module in modules
        if module.startswith("espnet3.systems.")
        and not module.startswith(("espnet3.systems.base", "espnet3.systems.esp2_s2t"))
    ]
    assert not foreign, foreign


def test_missing_nlsyms_is_rejected(tmp_path):
    config = _config(tmp_path)
    del config.tokenizer.nlsyms
    system = ESP2S2TSystem(training_config=config)
    with pytest.raises(RuntimeError, match="nlsyms"):
        system.train_tokenizer()


def test_nlsyms_can_come_from_a_file(tmp_path):
    symbols = tmp_path / "nlsyms.txt"
    symbols.write_text("<na>\n<nospeech>\n<eng>\n<asr>\n", encoding="utf-8")
    system = ESP2S2TSystem(training_config=_config(tmp_path, nlsyms=str(symbols)))
    assert system._special_symbols() == ["<na>", "<nospeech>", "<eng>", "<asr>"]


def test_vocab_size_must_exceed_the_reserved_symbols(tmp_path):
    """The symbols occupy the vocabulary before a single piece is learned."""
    system = ESP2S2TSystem(training_config=_config(tmp_path, vocab_size=4))
    with pytest.raises(RuntimeError, match="must exceed"):
        system.train_tokenizer()


def test_existing_training_text_is_reused(tmp_path):
    """The gather walks every corpus, so an interrupted run must not redo it."""
    config = _config(tmp_path)
    train_file = tmp_path / "data" / "train_tokenizer" / "train.txt"
    train_file.parent.mkdir(parents=True)
    train_file.write_text("<eng><asr><0.00> hello<1.00>", encoding="utf-8")

    system = ESP2S2TSystem(training_config=config)
    assert system._gather_text(train_file) == ["<eng><asr><0.00> hello<1.00>"]


def test_reuse_can_be_turned_off(tmp_path):
    config = _config(tmp_path, reuse_existing_text=False)
    train_file = tmp_path / "data" / "train_tokenizer" / "train.txt"
    train_file.parent.mkdir(parents=True)
    train_file.write_text("anything", encoding="utf-8")

    system = ESP2S2TSystem(training_config=config)
    with pytest.raises(RuntimeError, match="already exists"):
        system._gather_text(train_file)


def test_text_builder_is_instantiated_by_hydra(tmp_path, monkeypatch):
    """The builder is named by _target_ and called with the remaining keys."""
    module = tmp_path / "owsm_fake_builder.py"
    module.write_text(
        "def build(corpora):\n"
        "    return [f'<eng><asr><0.00> {c}<1.00>' for c in corpora]\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    config = _config(
        tmp_path,
        text_builder={
            "_target_": "owsm_fake_builder.build",
            # A list must reach the builder as a list, not a ListConfig.
            "corpora": ["spgispeech", "must_c"],
        },
    )
    system = ESP2S2TSystem(training_config=config)
    train_file = tmp_path / "data" / "train_tokenizer" / "train.txt"

    texts = system._gather_text(train_file)

    assert texts == [
        "<eng><asr><0.00> spgispeech<1.00>",
        "<eng><asr><0.00> must_c<1.00>",
    ]
    # The gather walks every corpus, so its result is cached for a rerun.
    assert train_file.read_text(encoding="utf-8") == "\n".join(texts)


def test_missing_text_builder_target_is_rejected(tmp_path):
    system = ESP2S2TSystem(training_config=_config(tmp_path, text_builder={}))
    with pytest.raises(RuntimeError, match="_target_"):
        system._gather_text(tmp_path / "absent.txt")


def test_symbols_survive_tokenization(tmp_path):
    """End to end: the tags must come back as single pieces, not characters."""
    spm = pytest.importorskip("sentencepiece")

    symbols = ["<na>", "<nospeech>", "<eng>", "<asr>", "<st_deu>", "<0.00>", "<1.00>"]
    config = _config(tmp_path, vocab_size=120, nlsyms=symbols)
    train_file = tmp_path / "data" / "train_tokenizer" / "train.txt"
    train_file.parent.mkdir(parents=True)
    # Enough distinct text for SentencePiece to reach the requested vocabulary.
    train_file.write_text(
        "\n".join(
            f"<eng><asr><0.00> the quick brown fox number {i} jumps over lazy "
            f"dogs again and again<1.00>"
            for i in range(200)
        ),
        encoding="utf-8",
    )

    ESP2S2TSystem(training_config=config).train_tokenizer()

    model = Path(config.tokenizer.save_path) / "bpe.model"
    assert model.is_file()
    processor = spm.SentencePieceProcessor(model_file=str(model))
    pieces = processor.encode("<eng><asr><0.00> the fox<1.00>", out_type=str)
    for symbol in ("<eng>", "<asr>", "<0.00>", "<1.00>"):
        assert symbol in pieces, (symbol, pieces)


@pytest.mark.parametrize("flag", [True, False])
def test_train_extremely_large_corpus_reaches_sentencepiece(tmp_path, flag):
    """The full mixture needs 64-bit suffix-array nodes; the flag is the switch."""
    spm_pb2 = pytest.importorskip("sentencepiece.sentencepiece_model_pb2")

    # unigram cannot reach bpe's vocabulary on a corpus this small.
    config = _config(
        tmp_path,
        vocab_size=60,
        model_type="unigram",
        train_extremely_large_corpus=flag,
    )
    train_file = tmp_path / "data" / "train_tokenizer" / "train.txt"
    train_file.parent.mkdir(parents=True)
    train_file.write_text(
        "\n".join(
            f"<eng><asr><0.00> the quick brown fox number {i} jumps over lazy "
            f"dogs again and again<1.00>"
            for i in range(200)
        ),
        encoding="utf-8",
    )

    ESP2S2TSystem(training_config=config).train_tokenizer()

    proto = spm_pb2.ModelProto()
    model = Path(config.tokenizer.save_path) / "unigram.model"
    proto.ParseFromString(model.read_bytes())
    assert proto.trainer_spec.train_extremely_large_corpus is flag


def _stats_config(tmp_path, **tokenizer):
    config = _config(tmp_path, **tokenizer)
    config.stats_dir = str(tmp_path / "stats")
    return config


def _write_tokens(tmp_path, count):
    save = Path(tmp_path / "bpe")
    save.mkdir(parents=True, exist_ok=True)
    (save / "tokens.txt").write_text(
        "\n".join(f"tok{i}" for i in range(count)), encoding="utf-8"
    )


def _write_shapes(tmp_path, mode, streams, body="a 7\n"):
    """collect_stats always writes both modes, so the fixtures must too."""
    stats = Path(tmp_path / "stats" / mode)
    stats.mkdir(parents=True, exist_ok=True)
    for stream in streams:
        (stats / f"{stream}_shape").write_text(body, encoding="utf-8")
    return stats


def test_text_shapes_become_two_dimensional(tmp_path):
    """A bare L contributes L*1 to a numel budget, i.e. nothing."""
    _write_tokens(tmp_path, 50)
    config = _stats_config(tmp_path)
    config.tokenizer.vocab_scaled_shapes = ["text", "text_prev"]
    system = ESP2S2TSystem(training_config=config)
    streams = ("text", "text_prev", "text_ctc")
    stats = _write_shapes(tmp_path, "train", streams, "a 7\nb 9\n")
    _write_shapes(tmp_path, "valid", streams, "a 7\nb 9\n")
    (stats / "feats_shape").write_text("a 100,128\nb 200,128\n", encoding="utf-8")

    system._append_vocab_size_to_text_shapes()

    # text and text_prev share the decoder logits tensor, so both scale with V.
    for stream in ("text", "text_prev"):
        assert (stats / f"{stream}_shape").read_text().split() == [
            "a",
            "7,50",
            "b",
            "9,50",
        ]
    # text_ctc does not: CTC projects the encoder, so its length never meets V.
    assert (stats / "text_ctc_shape").read_text() == "a 7\nb 9\n"
    # The speech shape must be left alone; it is already 2-D and is the key the
    # sampler sorts on.
    assert (stats / "feats_shape").read_text() == "a 100,128\nb 200,128\n"


def test_no_stream_is_scaled_unless_the_recipe_asks(tmp_path):
    """The default must stay empty so collect_stats needs only feats_shape.

    A flat batch_size reads no token shapes; defaulting to text and text_prev
    would make the stage raise wherever those files are not written.
    """
    _write_tokens(tmp_path, 50)
    system = ESP2S2TSystem(training_config=_stats_config(tmp_path))
    stats = _write_shapes(tmp_path, "train", ("text",))
    _write_shapes(tmp_path, "valid", ("text",))

    system._append_vocab_size_to_text_shapes()

    assert (stats / "text_shape").read_text() == "a 7\n"


def test_appending_vocab_size_is_idempotent(tmp_path):
    _write_tokens(tmp_path, 50)
    config = _stats_config(tmp_path)
    config.tokenizer.vocab_scaled_shapes = ["text", "text_prev"]
    system = ESP2S2TSystem(training_config=config)
    _write_shapes(tmp_path, "train", ("text", "text_prev"))
    stats = _write_shapes(tmp_path, "valid", ("text", "text_prev"))

    system._append_vocab_size_to_text_shapes()
    system._append_vocab_size_to_text_shapes()

    assert (stats / "text_shape").read_text() == "a 7,50\n"


def test_text_ctc_can_be_scaled_by_request(tmp_path):
    """The default leaves text_ctc 1-D, but a config may opt it in."""
    _write_tokens(tmp_path, 50)
    config = _stats_config(tmp_path)
    config.tokenizer.vocab_scaled_shapes = ["text", "text_prev", "text_ctc"]
    system = ESP2S2TSystem(training_config=config)
    streams = ("text", "text_prev", "text_ctc")
    stats = _write_shapes(tmp_path, "train", streams)
    _write_shapes(tmp_path, "valid", streams)

    system._append_vocab_size_to_text_shapes()

    assert (stats / "text_ctc_shape").read_text() == "a 7,50\n"


def test_a_configured_stream_without_a_shape_file_is_rejected(tmp_path):
    """Skipping it would hide that stream's cost from the batcher until OOM."""
    _write_tokens(tmp_path, 50)
    config = _stats_config(tmp_path)
    config.tokenizer.vocab_scaled_shapes = ["text", "text_prev"]
    system = ESP2S2TSystem(training_config=config)
    _write_shapes(tmp_path, "train", ("text",))
    _write_shapes(tmp_path, "valid", ("text", "text_prev"))

    with pytest.raises(RuntimeError, match="text_prev"):
        system._append_vocab_size_to_text_shapes()


def test_sampling_is_seeded_and_spans_the_whole_stream(tmp_path):
    """A prefix would bias the vocabulary toward whichever corpus is written first."""
    from espnet3.systems.esp2_s2t.system import _reservoir_sample

    lines = [f"line {i}" for i in range(1000)]
    first, seen = _reservoir_sample(iter(lines), 50, seed=0)
    again, _ = _reservoir_sample(iter(lines), 50, seed=0)
    other, _ = _reservoir_sample(iter(lines), 50, seed=1)

    assert seen == 1000 and len(first) == 50
    assert first == again, "the same seed must give the same vocabulary"
    assert first != other
    # Drawn from the whole stream, not the head.
    indices = [int(line.split()[1]) for line in first]
    assert max(indices) > 500, indices


def test_no_sample_size_keeps_everything(tmp_path):
    from espnet3.systems.esp2_s2t.system import _reservoir_sample

    kept, seen = _reservoir_sample(iter(["a", "b", "c"]), None, seed=0)
    assert kept == ["a", "b", "c"] and seen == 3


def test_gather_samples_and_reports(tmp_path, monkeypatch, caplog):
    module = tmp_path / "owsm_big_builder.py"
    module.write_text(
        "def build():\n    return (f'<eng><asr> line {i}' for i in range(500))\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    config = _config(
        tmp_path,
        sample_size=40,
        sample_seed=7,
        text_builder={"_target_": "owsm_big_builder.build"},
    )
    system = ESP2S2TSystem(training_config=config)
    train_file = tmp_path / "data" / "train_tokenizer" / "train.txt"

    with caplog.at_level("INFO"):
        texts = system._gather_text(train_file)

    assert len(texts) == 40
    assert "Sampled 40 of 500 lines (seed 7)" in caplog.text
    # Only the sample is written, not the stream it came from.
    assert len(train_file.read_text(encoding="utf-8").splitlines()) == 40


def test_nlsyms_can_be_a_callable(tmp_path):
    """The OWSM inventory is over 1700 symbols; a config cannot inline it."""
    module = tmp_path / "owsm_syms.py"
    module.write_text(
        "def symbols():\n    return ['<na>', '<nospeech>', '<eng>', '<asr>']\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        config = _config(tmp_path, nlsyms={"_target_": "owsm_syms.symbols"})
        system = ESP2S2TSystem(training_config=config)
        assert system._special_symbols() == ["<na>", "<nospeech>", "<eng>", "<asr>"]
    finally:
        sys.path.remove(str(tmp_path))
