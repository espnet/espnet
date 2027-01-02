"""The recipe-facing inference engine, ``F5TTSInference``.

Every test here is offline: the model is rebuilt from a tiny training config
written into ``tmp_path``, the checkpoint is one this module saves, and the
vocoder is stubbed. Nothing downloads.
"""

import logging
import sys
import types

import numpy as np
import pytest
import torch
import yaml
from omegaconf import OmegaConf

from espnet3.contract.inference import load_inference_contract
from espnet3.contract.kinds.audio import Audio
from espnet3.systems.base.inference_runner import InferenceRunner
from espnet3.systems.f5tts.src.f5tts import F5TTS
from espnet3.systems.f5tts.src.inference import (
    F5TTSInference,
    _chunk_text,
    _cross_fade,
)
from espnet3.utils.config_utils import load_default_config

TOKENS = ["<blank>", "<unk>", "a", "b", "c", " ", "<sos/eos>"]
MODEL_CONF = dict(
    hidden_size=32,
    depth=1,
    attention_heads=2,
    attention_head_size=16,
    feed_forward_multiplier=1,
    text_embedding_size=16,
    convolution_layers=1,
    ode_solver_method="euler",
)
FEATS_CONF = dict(
    fs=24000,
    n_fft=1024,
    hop_length=256,
    win_length=1024,
    n_mels=100,
)


class _StubVocos:
    """Stands in for Vocos: exposes ``decode``, upsamples by the hop length."""

    def decode(self, mel):
        """Return silence one hop length long per mel frame."""
        return torch.zeros(1, mel.shape[-1] * 256)


# ------------------------------------------------------------------- _chunk_text


def test_chunk_text_keeps_short_text_whole():
    """Text under the budget stays one chunk."""
    assert _chunk_text("Hello there.", max_chars=100) == ["Hello there."]


def test_chunk_text_splits_on_sentence_boundaries():
    """Longer text is cut between sentences, each chunk within the budget."""
    chunks = _chunk_text("One. Two. Three.", max_chars=9)

    assert chunks == ["One. Two.", "Three."]
    assert all(len(c.encode("utf-8")) <= 9 for c in chunks)


def test_chunk_text_splits_full_width_punctuation():
    """The zh boundary class has no trailing space, so it splits differently."""
    assert _chunk_text("你好。世界。", max_chars=9) == ["你好。", "世界。"]


def test_chunk_text_of_empty_text_is_empty():
    """Empty text gives no chunks."""
    assert _chunk_text("", max_chars=10) == []


def test_chunk_text_splits_arabic_script_punctuation():
    """Persian and Urdu sentence marks split cleanly instead of mid-sentence."""
    assert _chunk_text(
        "سلام، حالت چطور است؟ من خوب هستم؛ فردا می‌بینمت؟", max_chars=55
    ) == ["سلام، حالت چطور است؟", "من خوب هستم؛ فردا می‌بینمت؟"]
    assert _chunk_text("سلام، من خوب هستم", max_chars=24) == [
        "سلام،",
        "من خوب هستم",
    ]
    assert _chunk_text("من خوبم؛ تو چطوری؟", max_chars=25) == [
        "من خوبم؛",
        "تو چطوری؟",
    ]
    assert _chunk_text("یہ پہلا جملہ ہے۔ یہ دوسرا جملہ ہے۔", max_chars=40) == [
        "یہ پہلا جملہ ہے۔",
        "یہ دوسرا جملہ ہے۔",
    ]


def test_chunk_text_preserves_space_when_rejoining_arabic_script():
    """Re-joined Persian sentences keep their inter-sentence space."""
    text = "آیا امروز می‌آیی؟ فردا چطور است؟"

    assert _chunk_text(text, max_chars=100) == [text]
    assert _chunk_text(text, max_chars=45) == [
        "آیا امروز می‌آیی؟",
        "فردا چطور است؟",
    ]


def test_chunk_text_handles_persian_guillemets_and_decimal():
    """Closing guillemets after Arabic marks split; decimal separator stays intact."""
    assert _chunk_text("«سلام؟» من خوب هستم.", max_chars=30) == [
        "«سلام؟»",
        "من خوب هستم.",
    ]
    assert _chunk_text("«سلام.» من خوب هستم.", max_chars=25) == [
        "«سلام.» من",
        "خوب هستم.",
    ]
    assert _chunk_text("۳٫۱۴", max_chars=10) == ["۳٫۱۴"]
    assert _chunk_text("مقدار برابر ۳٫۱۴ است.", max_chars=40) == [
        "مقدار برابر ۳٫۱۴ است."
    ]


def test_chunk_text_keeps_ascii_closing_quote_and_decimal_behavior():
    """Arabic-script quote rules must not alter ASCII punctuation chunking."""
    assert _chunk_text('He said "Hi." Then left.', max_chars=19) == [
        'He said "Hi." Then',
        "left.",
    ]
    assert _chunk_text("(See note.) Then left.", max_chars=17) == [
        "(See note.) Then",
        "left.",
    ]
    assert _chunk_text("3.14", max_chars=10) == ["3.14"]


# -------------------------------------------------------------------- _cross_fade


def test_cross_fade_of_no_waves_returns_silence():
    """No waveforms give a single silent sample."""
    assert _cross_fade([], 0.1, 24000).shape == (1,)


def test_cross_fade_of_a_single_wave_is_a_passthrough():
    """A single waveform is returned as is."""
    wave = np.arange(10, dtype=np.float32)

    assert _cross_fade([wave], 0.1, 24000) is wave


def test_zero_duration_cross_fade_is_plain_concatenation():
    """A zero-length cross-fade concatenates the waveforms."""
    a = np.ones(4, dtype=np.float32)
    b = np.zeros(4, dtype=np.float32)

    np.testing.assert_array_equal(
        _cross_fade([a, b], 0.0, 24000), np.concatenate([a, b])
    )


def test_cross_fade_overlaps_and_shortens_the_result():
    """The overlap is shared, so the result is shorter and the level is kept."""
    a = np.ones(10, dtype=np.float32)
    b = np.ones(10, dtype=np.float32)
    n = 4  # 4 samples at sr=1000 is 0.004 s

    out = _cross_fade([a, b], 0.004, 1000)

    # The overlap is shared rather than appended, so the join costs n samples.
    assert len(out) == len(a) + len(b) - n
    # Two constant-1 ramps that sum to 1 leave the level untouched.
    np.testing.assert_allclose(out, np.ones(16, dtype=np.float32), atol=1e-6)


def test_cross_fade_falls_back_to_concatenation_when_a_wave_is_too_short():
    """An overlap that rounds to zero samples concatenates instead."""
    a = np.ones(3, dtype=np.float32)
    b = np.ones(3, dtype=np.float32)

    # 0.1 s at sr=1 rounds the overlap down to 0 samples.
    assert len(_cross_fade([a, b], 0.1, 1)) == 6


def test_a_sentence_longer_than_the_budget_is_split():
    """No internal punctuation must not mean an unbounded chunk."""
    text = "word " * 200  # 1000 bytes, nothing for the sentence splitter to use

    chunks = _chunk_text(text, max_chars=100)

    assert len(chunks) > 1
    assert all(len(chunk.encode("utf-8")) <= 100 for chunk in chunks)
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_an_over_long_cjk_sentence_splits_on_character_boundaries():
    """Cutting mid-character would corrupt the text before it is tokenized."""
    text = "字" * 300  # 900 bytes, 3 bytes per character

    chunks = _chunk_text(text, max_chars=90)

    assert all(len(chunk.encode("utf-8")) <= 90 for chunk in chunks)
    assert "".join(chunks) == text
    for chunk in chunks:
        chunk.encode("utf-8").decode("utf-8")  # would raise on a split character


def test_an_over_long_sentence_splits_at_word_boundaries():
    """Each chunk is spoken as its own utterance, so a split word is audible."""
    text = "the quick brown fox jumps over the lazy dog"

    chunks = _chunk_text(text, max_chars=16)

    # Every chunk must consist of whole words from the input.
    words = set(text.split())
    for chunk in chunks:
        assert set(chunk.split()) <= words, f"{chunk!r} contains a word fragment"
    assert " ".join(chunks) == text


def test_a_split_landing_on_a_space_does_not_strand_a_fragment():
    """The boundary is consumed as the separator, not left mid-word."""
    assert _chunk_text("abc de", max_chars=4) == ["abc", "de"]


def test_a_word_wider_than_the_budget_falls_back_to_a_character_split():
    """No whitespace to cut at, so the budget still has to be honoured."""
    chunks = _chunk_text("supercalifragilistic", max_chars=6)

    assert all(len(chunk.encode("utf-8")) <= 6 for chunk in chunks)
    assert "".join(chunks) == "supercalifragilistic"


def test_a_single_character_wider_than_the_budget_is_still_emitted():
    """Degenerate budget: there is nothing smaller to cut to."""
    assert _chunk_text("字", max_chars=1) == ["字"]


# ------------------------------------------------------------------- fixtures


@pytest.fixture
def train_config(tmp_path):
    """A minimal training YAML of the shape the recipe writes."""
    token_file = tmp_path / "tokens.txt"
    token_file.write_text("\n".join(TOKENS) + "\n", encoding="utf-8")
    cfg = {
        "model": {
            "_target_": "espnet3.systems.f5tts.src.f5tts.F5TTS",
            "token_list": str(token_file),
            "feats_extract_config": dict(FEATS_CONF),
            **dict(MODEL_CONF),
        },
        "dataset": {
            "preprocessor": {
                "_target_": "espnet2.train.preprocessor.CommonPreprocessor",
                "token_type": "char",
                "token_list": list(TOKENS),
            }
        },
    }
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture
def reference_model(train_config):
    """The same architecture the engine will rebuild from ``train_config``."""
    cfg = yaml.safe_load(train_config.read_text(encoding="utf-8"))["model"]
    return F5TTS(
        token_list=cfg["token_list"],
        feats_extract_config=cfg["feats_extract_config"],
        **MODEL_CONF,
    )


@pytest.fixture
def checkpoint_path(tmp_path, reference_model):
    """Save the reference model's weights as a Lightning-style checkpoint."""
    path = tmp_path / "last.ckpt"
    torch.save({"state_dict": reference_model.state_dict()}, path)
    return path


@pytest.fixture
def stub_vocoder(monkeypatch):
    """Replace the Vocos download with :class:`_StubVocos`."""
    monkeypatch.setattr(
        F5TTSInference, "_load_vocoder", lambda self, path: _StubVocos()
    )


@pytest.fixture
def engine(train_config, checkpoint_path, stub_vocoder):
    """Build an engine on the tiny model with a stub vocoder and fixed seed."""
    return F5TTSInference(
        train_config=str(train_config),
        checkpoint_path=str(checkpoint_path),
        ode_solver_steps=2,
        cross_fade_duration=0.0,
        seed=0,
    )


# --------------------------------------------------------------- construction


def test_construction_wires_up_the_model_parts(engine):
    """The engine holds the pieces generation needs, not the wrapper alone."""
    assert engine.cfm is engine.model.cfm
    assert engine.feats_extract is engine.model.feats_extract
    # hop_length is read from the config rather than assumed.
    assert engine.hop_length == 256


def test_sample_rate_defaults_to_the_models(engine):
    """Unset, the rate is the one the mel front end was configured with."""
    assert engine.target_sample_rate == FEATS_CONF["fs"]


def test_a_sample_rate_other_than_the_models_is_refused(
    train_config, checkpoint_path, stub_vocoder
):
    """A 16 kHz rate on a 24 kHz model would resample and mislabel the audio."""
    with pytest.raises(ValueError, match="target_sample_rate=16000"):
        F5TTSInference(
            train_config=str(train_config),
            checkpoint_path=str(checkpoint_path),
            target_sample_rate=16000,
        )
    # The model's own rate, given explicitly as older configs do, is accepted.
    engine = F5TTSInference(
        train_config=str(train_config),
        checkpoint_path=str(checkpoint_path),
        target_sample_rate=FEATS_CONF["fs"],
    )
    assert engine.target_sample_rate == FEATS_CONF["fs"]


def test_a_vocoder_at_another_rate_is_refused(
    monkeypatch, train_config, checkpoint_path
):
    """Vocos reports its training rate on its mel feature extractor."""
    vocoder = _StubVocos()
    vocoder.feature_extractor = types.SimpleNamespace(
        mel_spec=types.SimpleNamespace(sample_rate=22050)
    )
    monkeypatch.setattr(F5TTSInference, "_load_vocoder", lambda self, path: vocoder)

    with pytest.raises(ValueError, match="vocoder produces 22050 Hz"):
        F5TTSInference(
            train_config=str(train_config), checkpoint_path=str(checkpoint_path)
        )


def test_checkpoint_weights_are_actually_loaded(engine, reference_model):
    """A silent load failure would leave random weights behind."""
    loaded = dict(engine.model.state_dict())
    for key, expected in reference_model.state_dict().items():
        torch.testing.assert_close(loaded[key], expected)


def test_ema_weights_are_preferred_when_present(
    tmp_path, train_config, reference_model, stub_vocoder
):
    """Training saves EMA weights under their own prefixed key."""
    ema = {
        "ema_model." + k: torch.zeros_like(v)
        for k, v in reference_model.state_dict().items()
    }
    path = tmp_path / "ema.ckpt"
    torch.save(
        {"state_dict": reference_model.state_dict(), "ema_model_state_dict": ema}, path
    )

    engine = F5TTSInference(train_config=str(train_config), checkpoint_path=str(path))

    # The EMA copy is all zeros, so picking it up is unambiguous.
    for value in engine.model.state_dict().values():
        if value.is_floating_point():
            assert torch.all(value == 0)


def test_ema_is_skipped_when_use_ema_is_off(
    tmp_path, train_config, reference_model, stub_vocoder
):
    """With ``use_ema=False`` the raw weights are loaded, not the EMA ones."""
    ema = {
        "ema_model." + k: torch.zeros_like(v)
        for k, v in reference_model.state_dict().items()
    }
    path = tmp_path / "ema.ckpt"
    torch.save(
        {"state_dict": reference_model.state_dict(), "ema_model_state_dict": ema}, path
    )

    engine = F5TTSInference(
        train_config=str(train_config), checkpoint_path=str(path), use_ema=False
    )

    loaded = dict(engine.model.state_dict())
    for key, expected in reference_model.state_dict().items():
        torch.testing.assert_close(loaded[key], expected)


def test_a_config_without_a_model_target_is_rejected(tmp_path, checkpoint_path):
    """A training config without ``model._target_`` is refused."""
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"model": {"hidden_size": 32}}), encoding="utf-8")

    with pytest.raises(ValueError, match="model._target_"):
        F5TTSInference(train_config=str(path), checkpoint_path=str(checkpoint_path))


def test_a_config_without_a_token_list_is_rejected(
    tmp_path, train_config, checkpoint_path, stub_vocoder
):
    """A training config without a token list is refused."""
    cfg = yaml.safe_load(train_config.read_text(encoding="utf-8"))
    del cfg["dataset"]["preprocessor"]["token_list"]
    path = tmp_path / "no_tokens.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(ValueError, match="token_list"):
        F5TTSInference(train_config=str(path), checkpoint_path=str(checkpoint_path))


def test_a_vocab_file_selects_the_pinyin_tokenizer(
    tmp_path, train_config, checkpoint_path, stub_vocoder
):
    """``vocab_file`` routes to F5's own pinyin vocab instead of espnet2's."""
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(TOKENS) + "\n", encoding="utf-8")
    cfg = yaml.safe_load(train_config.read_text(encoding="utf-8"))
    cfg["dataset"]["preprocessor"] = {
        "_target_": "espnet3.systems.f5tts.src.preprocessor.F5PinyinPreprocessor",
        "vocab_file": str(vocab),
    }
    path = tmp_path / "pinyin.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    engine = F5TTSInference(
        train_config=str(path), checkpoint_path=str(checkpoint_path)
    )

    # Built lazily, so this asserts the branch was taken, not pypinyin's output.
    assert callable(engine._tokenize)


# ----------------------------------------------------------------- generation


def test_infer_one_returns_a_waveform(engine):
    """``infer_one`` returns a non-empty mono float32 waveform."""
    wav = engine.infer_one(
        "abc", np.zeros(24000 // 2, dtype=np.float32), reference_text="ab"
    )

    assert wav.ndim == 1 and wav.dtype == np.float32
    assert len(wav) > 1


def test_infer_one_requires_the_reference_transcript(engine):
    """A missing transcript is refused, not replaced by the target text."""
    with pytest.raises(TypeError):
        engine.infer_one("abc", np.zeros(24000 // 2, dtype=np.float32))
    for empty in ("", "   "):
        with pytest.raises(ValueError, match="reference_text is required"):
            engine.infer_one("abc", np.zeros(24000 // 2, dtype=np.float32), empty)


def test_a_stereo_reference_is_downmixed(engine):
    """A two-channel reference is averaged to mono."""
    wav = engine.infer_one(
        "abc", np.zeros((2, 24000 // 2), dtype=np.float32), reference_text="ab"
    )

    assert wav.ndim == 1


def test_call_returns_a_wav_entry_for_a_single_sample(engine):
    """Calling the engine on one sample returns only a ``wav`` array."""
    out = engine(
        text="abc", speech=np.zeros(24000 // 2, dtype=np.float32), reference_text="ab"
    )

    assert set(out) == {"wav"}
    assert isinstance(out["wav"], np.ndarray)


def test_call_maps_over_a_batch(engine):
    """Lists of inputs give one waveform per item."""
    audio = [np.zeros(24000 // 2, dtype=np.float32)] * 2

    out = engine(
        text=["abc", "ba"], reference_speech=audio, reference_text=["ab", "ab"]
    )

    assert len(out["wav"]) == 2


def test_call_without_a_reference_is_refused(engine):
    """A call without reference audio is refused."""
    with pytest.raises(ValueError, match="No reference audio"):
        engine(text="abc", reference_text="ab")


def test_call_without_a_reference_transcript_is_refused(engine):
    """A call without the reference transcript is refused, single or batched."""
    audio = np.zeros(24000 // 2, dtype=np.float32)
    with pytest.raises(ValueError, match="No reference transcript"):
        engine(text="abc", reference_speech=audio)
    with pytest.raises(ValueError, match="No reference transcript"):
        engine(text=["abc", "ba"], reference_speech=[audio, audio])


# ------------------------------------------------------- vocoder construction
#
# These exercise the real ``_load_vocoder`` (the ``engine`` fixture stubs the
# whole method out) by standing a fake vocos package up in ``sys.modules``,
# since the real one would otherwise reach for the network.


class _FakeVocosModel:
    """Stands in for a loaded Vocos model: records the weights it is given."""

    def __init__(self):
        """Start with no weights loaded."""
        self.loaded_state = None

    def load_state_dict(self, state):
        """Remember the state dict it was given."""
        self.loaded_state = state

    def to(self, device):
        """Return itself, as a device move would."""
        return self

    def eval(self):
        """Return itself, as switching to eval mode would."""
        return self


def _install_fake_vocos(monkeypatch, created):
    """Put a fake ``vocos`` module in ``sys.modules`` that records its calls."""
    module = types.ModuleType("vocos")

    class Vocos:
        """Stands in for ``vocos.Vocos``: records how it was built."""

        @staticmethod
        def from_pretrained(repo):
            """Record the repository and return a fake model."""
            created["repo"] = repo
            return _FakeVocosModel()

        @staticmethod
        def from_hparams(config_path):
            """Record the config path and return a fake model."""
            created["config_path"] = config_path
            return _FakeVocosModel()

    module.Vocos = Vocos
    monkeypatch.setitem(sys.modules, "vocos", module)


def test_vocos_is_fetched_from_the_default_repo(
    monkeypatch, train_config, checkpoint_path
):
    """Without ``vocoder_path`` the default Vocos repository is used."""
    created = {}
    _install_fake_vocos(monkeypatch, created)

    F5TTSInference(train_config=str(train_config), checkpoint_path=str(checkpoint_path))

    assert created["repo"] == "charactr/vocos-mel-24khz"


def test_a_local_vocoder_path_is_loaded_from_disk(
    monkeypatch, tmp_path, train_config, checkpoint_path
):
    """An offline recipe points at a checkout instead of the hub."""
    created = {}
    _install_fake_vocos(monkeypatch, created)
    vocoder_dir = tmp_path / "vocos"
    vocoder_dir.mkdir()
    (vocoder_dir / "config.yaml").write_text("{}", encoding="utf-8")
    torch.save({"weight": torch.zeros(1)}, vocoder_dir / "pytorch_model.bin")

    engine = F5TTSInference(
        train_config=str(train_config),
        checkpoint_path=str(checkpoint_path),
        vocoder_path=str(vocoder_dir),
    )

    assert created["config_path"] == f"{vocoder_dir}/config.yaml"
    assert "repo" not in created  # the hub was not consulted
    assert engine.vocoder.loaded_state is not None


# ------------------------------------------------------------ checkpoint loading


def test_a_partial_checkpoint_still_loads(
    tmp_path, train_config, reference_model, stub_vocoder, caplog
):
    """strict=False, so a key mismatch is a warning rather than a crash."""
    state = dict(reference_model.state_dict())
    state.pop(next(iter(state)))
    state["not_a_real_parameter"] = torch.zeros(1)
    path = tmp_path / "partial.ckpt"
    torch.save({"state_dict": state}, path)

    with caplog.at_level(logging.WARNING):
        F5TTSInference(train_config=str(train_config), checkpoint_path=str(path))

    assert "missing keys" in caplog.text
    assert "unexpected keys" in caplog.text


# ------------------------------------------------------ remaining load paths


@pytest.fixture
def restore_g2p_registry():
    """register_f5_pinyin_g2p mutates espnet2 globals; undo it afterwards.

    It appends to ``g2p_choices``, replaces ``PhonemeTokenizer.__init__`` and
    flips the module-level ``_REGISTERED`` flag, so without this the tests that
    run after it see a patched tokenizer.
    """
    import espnet2.text.phoneme_tokenizer as pt
    from espnet3.systems.f5tts.src import pinyin

    choices = list(pt.g2p_choices)
    init = pt.PhonemeTokenizer.__init__
    registered = pinyin._REGISTERED
    yield
    pt.g2p_choices[:] = choices
    pt.PhonemeTokenizer.__init__ = init
    pinyin._REGISTERED = registered


def test_the_f5_pinyin_g2p_is_registered_when_the_config_asks_for_it(
    tmp_path, train_config, checkpoint_path, stub_vocoder, restore_g2p_registry
):
    """g2p_type: f5_pinyin has to be patched into espnet2 before use."""
    import espnet2.text.phoneme_tokenizer as pt

    cfg = yaml.safe_load(train_config.read_text(encoding="utf-8"))
    cfg["dataset"]["preprocessor"]["g2p_type"] = "f5_pinyin"
    cfg["dataset"]["preprocessor"]["token_type"] = "phn"
    path = tmp_path / "g2p.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    F5TTSInference(train_config=str(path), checkpoint_path=str(checkpoint_path))

    assert "f5_pinyin" in pt.g2p_choices


# ----------------------------------------------------- degenerate generation


def test_the_prompt_is_measured_with_the_mel_cfm_uses(engine):
    """samples // hop under-counts the centre-padded vocos front end by one.

    Slicing with the short value leaves the prompt's last frame at the head of
    the generated audio.
    """
    captured = {}
    real_sample = engine.cfm.sample

    def spy(cond, text, duration, **kwargs):
        """Record the requested duration and prompt length, then return silence."""
        captured["duration"] = duration
        captured["prompt_frames"] = engine.cfm.mel_spec(cond).shape[-1]
        return torch.zeros(1, duration, 100), None

    engine.cfm.sample = spy
    try:
        wav = engine.infer_one(
            "abc", np.random.randn(8000).astype(np.float32), reference_text="ab"
        )
    finally:
        engine.cfm.sample = real_sample

    # The stub vocoder upsamples one mel frame to 256 samples.
    generated_frames = len(wav) // 256
    assert generated_frames == captured["duration"] - captured["prompt_frames"]
    assert captured["prompt_frames"] == 8000 // 256 + 1  # not 8000 // 256


def test_a_silent_reference_does_not_produce_nan(engine):
    """rms == 0 would make target_rms / rms divide by zero and NaN everything."""
    wav = engine.infer_one(
        "abc", np.zeros(24000 // 2, dtype=np.float32), reference_text="ab"
    )

    assert not np.isnan(wav).any()


@pytest.mark.parametrize(
    "reference, target, joined",
    [
        ("How are you?", "I am fine.", "How are you? I am fine."),
        ("حالت چطور است؟", "من خوب هستم.", "حالت چطور است؟ من خوب هستم."),
        ("حالت چطور است", "من خوب هستم.", "حالت چطور است من خوب هستم."),
        ("Как дела", "Хорошо.", "Как дела Хорошо."),
        ("안녕하세요", "좋네요.", "안녕하세요 좋네요."),
        ("你好吗？", "我很好。", "你好吗？我很好。"),
        ("他说“你好。”", "我很好。", "他说“你好。”我很好。"),
        ("你好吗?", "我很好。", "你好吗? 我很好。"),
        ("He said “hi.”", "Then left.", "He said “hi.” Then left."),
    ],
)
def test_reference_and_target_are_joined_by_script(
    engine, monkeypatch, reference, target, joined
):
    """A space separates them unless the script is written without spaces."""
    seen = []

    def tokenize(text):
        seen.append(text)
        return np.zeros(4, dtype=np.int64)

    monkeypatch.setattr(engine, "_tokenize", tokenize)
    engine.infer_one(
        target, np.zeros(24000 // 2, dtype=np.float32), reference_text=reference
    )

    assert seen == [joined]


def test_mismatched_batch_lengths_are_rejected(engine):
    """zip would truncate silently and misalign outputs with test samples."""
    with pytest.raises(ValueError, match="matching lengths"):
        engine(
            text=["a", "b", "c"],
            reference_speech=[np.zeros(1200, dtype=np.float32)] * 2,
            reference_text=["x", "y"],
        )


def test_empty_target_text_returns_silence(engine):
    """Nothing to say, so there are no chunks to synthesize."""
    wav = engine.infer_one(
        "", np.zeros(24000 // 2, dtype=np.float32), reference_text="ab"
    )

    np.testing.assert_array_equal(wav, np.zeros(1, dtype=np.float32))


def test_a_chunk_that_generates_no_frames_is_dropped(engine, monkeypatch):
    """If the solver returns only the prompt there is nothing left to vocode."""

    def prompt_only(cond, text, duration, **kwargs):
        # Return exactly the reference length, so the generated span is empty.
        """Return exactly the prompt's length, so nothing new is generated."""
        ref_len = cond.shape[-1] // engine.hop_length
        return torch.zeros(1, ref_len, 100), None

    monkeypatch.setattr(engine.cfm, "sample", prompt_only)

    wav = engine.infer_one(
        "abc", np.zeros(24000 // 2, dtype=np.float32), reference_text="ab"
    )

    np.testing.assert_array_equal(wav, np.zeros(1, dtype=np.float32))


# ------------------------------------------------- through the infer runner
#
# The template names the engine directly as the runner's model: the contract
# shapes the inputs, the engine synthesizes, the contract checks the output.


def _template_contract():
    """Return the contract ``egs3/TEMPLATE/f5tts/conf/inference.yaml`` declares."""
    config = load_default_config("inference.yaml", "egs3.TEMPLATE.f5tts")
    return load_inference_contract(OmegaConf.to_container(config.contract))


def _runner_item(utt_id, reference):
    """One test item as an F5-TTS eval dataset serves it."""
    return {
        "utt_id": utt_id,
        "text": "abc",
        "reference_speech": reference,
        "reference_text": "ab",
        "speaker": "ignored",
    }


def _forward(idx, dataset, engine):
    """Run the shared runner on ``idx`` with the template's contract."""
    return InferenceRunner.forward(
        idx,
        dataset=dataset,
        model=engine,
        input_key=["text", "reference_speech", "reference_text"],
        inference_contract=_template_contract(),
    )


def test_the_engine_serves_the_infer_stage_runner(engine):
    """The runner reads ``input_key``, checks the contract and stamps the ``utt_id``.

    What the template inference config says: the three inputs are picked out
    of the item by name, the record gets the item's id, the waveform comes
    back as an Audio at the contract's rate, and undeclared columns are
    ignored.
    """
    reference = np.random.RandomState(0).randn(4800).astype(np.float32)

    output = _forward(0, {0: _runner_item("u0", reference)}, engine)

    assert output["utt_id"] == "u0"
    assert isinstance(output["wav"], Audio) and output["wav"].rate == 24000
    assert output["wav"].array.dtype == np.float32 and output["wav"].array.ndim == 1
    assert "speaker" not in output


def test_the_runner_maps_a_batch_over_the_engine(engine):
    """A batch of indices gives one checked record per item, in order."""
    reference = np.random.RandomState(0).randn(4800).astype(np.float32)
    dataset = {i: _runner_item(f"u{i}", reference) for i in range(2)}

    outputs = _forward([0, 1], dataset, engine)

    assert [output["utt_id"] for output in outputs] == ["u0", "u1"]
    for output in outputs:
        assert isinstance(output["wav"], Audio) and output["wav"].rate == 24000
        assert output["wav"].array.ndim == 1 and output["wav"].array.size > 0


def test_the_contract_shapes_the_reference_before_the_engine_sees_it(
    engine, monkeypatch
):
    """A stereo 48 kHz Gradio pair reaches the engine mono at 24 kHz."""
    seen = []
    infer_one = engine.infer_one

    def recording_infer_one(target_text, reference_audio, reference_text):
        """Remember the reference the runner handed over, then synthesize."""
        seen.append(reference_audio)
        return infer_one(target_text, reference_audio, reference_text)

    monkeypatch.setattr(engine, "infer_one", recording_infer_one)
    stereo_at_48k = (48000, np.zeros((48000, 2), dtype=np.int16))

    output = _forward("u1", {"u1": _runner_item("u1", stereo_at_48k)}, engine)

    (reference_audio,) = seen
    assert isinstance(reference_audio, Audio) and reference_audio.rate == 24000
    assert reference_audio.array.ndim == 1
    assert abs(len(reference_audio.array) - 24000) <= 1
    assert output["utt_id"] == "u1"
    # A missing input is refused by the contract before the model runs.
    incomplete = _runner_item("u2", stereo_at_48k)
    del incomplete["reference_text"]
    with pytest.raises(KeyError, match="reference_text"):
        _forward("u2", {"u2": incomplete}, engine)
    assert len(seen) == 1


def test_a_reference_file_is_read_by_the_contract(engine, tmp_path):
    """A path is read and resampled by the contract, not by the engine."""
    import soundfile

    path = tmp_path / "prompt.wav"
    soundfile.write(path, np.zeros(8000, dtype=np.float32), 16000)

    output = _forward(0, {0: _runner_item("u0", str(path))}, engine)

    assert isinstance(output["wav"], Audio) and output["wav"].rate == 24000


def test_an_audio_reference_is_taken_at_its_own_rate(engine):
    """The engine accepts an ``Audio`` and refuses one at another rate."""
    samples = np.random.RandomState(0).randn(4800).astype(np.float32)

    wav = engine.infer_one("abc", Audio(samples, 24000), "ab")
    assert wav.dtype == np.float32 and wav.ndim == 1

    with pytest.raises(ValueError, match="16000 Hz but the model takes 24000 Hz"):
        engine.infer_one("abc", Audio(samples, 16000), "ab")


def test_sample_rate_is_the_rate_the_contract_defaults_to(engine):
    """``sample_rate`` exposes the engine's rate to a contract that names none."""
    assert engine.sample_rate == engine.target_sample_rate == 24000
