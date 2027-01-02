import logging
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from espnet2.train.collate_fn import HuBERTCollateFn
from espnet2.train.preprocessor import (
    CommonPreprocessor,
    EnhPreprocessor,
    LIDMultiLabelPreprocessor,
    LIDPreprocessor,
    LIDSoftLabelPreprocessor,
    Qwen2AudioPreprocessor,
    S2TCTCPreprocessor,
    S2TPreprocessor,
    SpkPreprocessor,
)


def _build_preprocessor(**kwargs):
    return CommonPreprocessor(
        train=False,
        token_type="word",
        token_list=["<unk>", "hello"],
        **kwargs,
    )


@pytest.mark.execution_timeout(300)
def test_qwen2audio_preprocessor():
    preprocessor = Qwen2AudioPreprocessor(sampling_rate=16000)
    assert preprocessor.sampling_rate == 16000

    data = {
        "text": "hello world",
        "speech": np.random.randn(16000).astype(np.float32),
    }

    out = preprocessor("utt1", data)

    assert isinstance(out["input_ids"], np.ndarray)
    assert isinstance(out["attention_mask"], np.ndarray)
    assert isinstance(out["input_features"], np.ndarray)
    assert isinstance(out["feature_attention_mask"], np.ndarray)
    assert out["input_ids"].ndim == 1
    assert out["input_features"].ndim == 2


@pytest.mark.execution_timeout(10)
def test_qwen2audio_preprocessor_invalid_sampling_rate():
    with pytest.raises(NotImplementedError, match="16kHz only"):
        Qwen2AudioPreprocessor(sampling_rate=8000)


@pytest.mark.execution_timeout(10)
def test_long_text_warns_only_once(caplog):
    preprocessor = _build_preprocessor()
    long_text = " ".join(["hello"] * 600)

    with caplog.at_level(logging.WARNING):
        for i in range(5):
            preprocessor(f"utt{i}", {"text": long_text})

    warnings = [r for r in caplog.records if "exceeds" in r.getMessage()]
    assert len(warnings) == 1


@pytest.mark.execution_timeout(10)
def test_short_text_does_not_warn(caplog):
    preprocessor = _build_preprocessor()

    with caplog.at_level(logging.WARNING):
        preprocessor("utt", {"text": "hello hello"})

    assert not [r for r in caplog.records if "exceeds" in r.getMessage()]


@pytest.mark.execution_timeout(10)
def test_threshold_is_configurable(caplog):
    preprocessor = _build_preprocessor(text_length_warning_thres=10)

    with caplog.at_level(logging.WARNING):
        preprocessor("utt", {"text": " ".join(["hello"] * 20)})

    warnings = [r for r in caplog.records if "exceeds" in r.getMessage()]
    assert len(warnings) == 1
    assert "10" in warnings[0].getMessage()


@pytest.mark.execution_timeout(10)
def test_warning_can_be_disabled(caplog):
    preprocessor = _build_preprocessor(text_length_warning_thres=0)

    with caplog.at_level(logging.WARNING):
        preprocessor("utt", {"text": " ".join(["hello"] * 600)})

    assert not [r for r in caplog.records if "exceeds" in r.getMessage()]


@pytest.mark.execution_timeout(10)
def test_pretokenized_text_is_passed_through(caplog):
    preprocessor = _build_preprocessor()

    with caplog.at_level(logging.WARNING):
        out = preprocessor("utt", {"text": np.arange(600)})

    assert out["text"].shape == (600,)
    assert not [r for r in caplog.records if "exceeds" in r.getMessage()]


@pytest.mark.parametrize(
    "preprocessor_class", [S2TPreprocessor, S2TCTCPreprocessor], ids=["s2t", "s2t_ctc"]
)
def test_the_s2t_preprocessors_pass_the_augmentation_through(preprocessor_class):
    # both inherit _speech_process, and neither forwarded the arguments that
    # turn it on; the CTC one is what OWSM-CTC trains with
    effects = [[1.0, "speed_perturb", {"factor": 1.1}]]
    preprocessor = preprocessor_class(
        train=True,
        token_type="word",
        # the symbols these preprocessors look up when they are built
        token_list=[
            "<unk>",
            "hello",
            "<notimestamps>",
            "<0.00>",
            "<30.00>",
            "<nolang>",
        ],
        data_aug_effects=effects,
        data_aug_num=[1, 1],
        data_aug_prob=1.0,
    )
    assert preprocessor.data_aug is not None
    assert preprocessor.data_aug_prob == 1.0


@pytest.mark.parametrize(
    "text, time_apply_prob, expected",
    [
        # Data without timestamps has <notimestamps> in the text file
        (
            "<eng> <asr> <notimestamps> hello",
            0.0,
            "<eng> <asr> <notimestamps> hello",
        ),
        (
            "<eng> <asr> <notimestamps> hello",
            1.0,
            "<eng> <asr> <notimestamps> hello",
        ),
        ("<eng> <asr> <0.00> hello <0.02>", 0.0, "<eng> <asr> <notimestamps> hello"),
        ("<eng> <asr> <0.00> hello <0.02>", 1.0, "<eng> <asr> <0.00> hello <0.02>"),
    ],
)
def test_s2t_preprocessor_has_one_notimestamps_symbol(text, time_apply_prob, expected):
    token_list = ["<unk>", "<space>", "<eng>", "<asr>", "hello", "<notimestamps>"]
    token_list += ["<0.00>", "<0.02>", "<30.00>"]
    preprocessor = S2TPreprocessor(
        train=True,
        token_type="word",
        token_list=token_list,
        speech_init_silence=0.0,
        time_apply_prob=time_apply_prob,
    )

    # The preprocessor drops the first token, which is a space for BPE
    out = preprocessor("utt", {"text": "<space> " + text})

    assert " ".join(token_list[i] for i in out["text"]) == expected


@pytest.fixture()
def lang2utt(tmp_path):
    """Write a three-language lang2utt file."""
    path = tmp_path / "lang2utt"
    path.write_text("ara u1\neng u2\njpn u3\n", encoding="utf-8")
    return path


def _label_set_preprocessor(preprocessor_class, lang2utt, **kwargs):
    """Build a LID label-set preprocessor without data augmentation."""
    return preprocessor_class(
        train=False,
        lang2utt=str(lang2utt),
        fix_duration=False,
        noise_apply_prob=0.0,
        rir_apply_prob=0.0,
        **kwargs,
    )


@pytest.mark.parametrize(
    "preprocessor_class,raw,expected",
    [
        (LIDSoftLabelPreprocessor, "eng", [0.0, 1.0, 0.0]),
        (LIDSoftLabelPreprocessor, "ara eng", [0.5, 0.5, 0.0]),
        (LIDSoftLabelPreprocessor, "jpn ara eng", [1 / 3, 1 / 3, 1 / 3]),
        (LIDMultiLabelPreprocessor, "eng", [0.0, 1.0, 0.0]),
        (LIDMultiLabelPreprocessor, "ara eng", [1.0, 1.0, 0.0]),
        (LIDMultiLabelPreprocessor, "jpn ara eng", [1.0, 1.0, 1.0]),
    ],
)
def test_lid_target_preprocessor_label_sets(
    lang2utt, preprocessor_class, raw, expected
):
    """Soft labels split the mass over the languages; multi-labels set each to 1."""
    preprocessor = _label_set_preprocessor(preprocessor_class, lang2utt)
    speech = np.zeros(1600, dtype=np.float32)
    data = preprocessor("u1", {"speech": speech, "lid_labels": raw})
    assert data["lid_labels"].dtype == np.float32
    np.testing.assert_allclose(data["lid_labels"], expected)


@pytest.mark.parametrize(
    "preprocessor_class", [LIDSoftLabelPreprocessor, LIDMultiLabelPreprocessor]
)
@pytest.mark.parametrize(
    "raw,error,message",
    [
        ("", ValueError, "empty"),
        ("eng eng", ValueError, "duplicate"),
        ("missing", KeyError, "unknown"),
    ],
)
def test_lid_target_preprocessor_rejects_invalid_labels(
    lang2utt, preprocessor_class, raw, error, message
):
    """Empty, duplicate and unknown labels raise errors."""
    preprocessor = _label_set_preprocessor(preprocessor_class, lang2utt)
    with pytest.raises(error, match=message):
        preprocessor("u1", {"speech": np.zeros(1600, np.float32), "lid_labels": raw})


@pytest.mark.parametrize(
    "preprocessor_class", [LIDSoftLabelPreprocessor, LIDMultiLabelPreprocessor]
)
def test_lid_target_preprocessor_rejects_lang2vec_table(
    tmp_path, lang2utt, preprocessor_class
):
    """lang2vec targets are not defined for label sets and are rejected."""
    table = tmp_path / "lang2vec"
    table.write_text("ara 0.1 0.2\neng 0.3 0.4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lang2vec_table"):
        _label_set_preprocessor(preprocessor_class, lang2utt, lang2vec_table=str(table))


@pytest.mark.parametrize(
    "preprocessor_class", [LIDSoftLabelPreprocessor, LIDMultiLabelPreprocessor]
)
def test_lid_target_preprocessor_passes_speech_only_data(lang2utt, preprocessor_class):
    """Data without lid_labels (inference, statistics) is processed unchanged."""
    preprocessor = _label_set_preprocessor(preprocessor_class, lang2utt)
    speech = np.zeros(1600, dtype=np.float32)
    data = preprocessor("u1", {"speech": speech})
    assert list(data) == ["speech"]
    np.testing.assert_array_equal(data["speech"], speech)


def _write_delayed_impulse_rir(tmp_path, delay):
    import soundfile

    rir = np.zeros(64)
    rir[delay] = 1.0
    wav = tmp_path / "rir.wav"
    soundfile.write(wav, rir, 16000, subtype="FLOAT")
    scp = tmp_path / "rir.scp"
    scp.write_text(f"rir1 {wav}\n")
    return str(scp)


@pytest.mark.parametrize("remove_delay", [False, True])
def test_rir_remove_delay_keeps_speech_aligned(tmp_path, remove_delay):
    # an RIR that is a pure impulse after `delay` samples only shifts the signal,
    # so removing the direct-path delay must give back the input unchanged
    delay = 20
    preprocessor = CommonPreprocessor(
        train=True,
        rir_scp=_write_delayed_impulse_rir(tmp_path, delay),
        rir_apply_prob=1.0,
        rir_remove_delay=remove_delay,
    )
    rng = np.random.default_rng(0)
    speech = (0.1 * rng.standard_normal(1600)).astype(np.float64)
    out = preprocessor("utt1", {"speech": speech.copy()})["speech"].reshape(-1)
    assert out.shape == speech.shape
    if remove_delay:
        np.testing.assert_allclose(out, speech, rtol=1e-5, atol=1e-6)
    else:
        # the tail falls off the end and the power is renormalized, so compare
        # the shifted signal up to a scale factor
        np.testing.assert_allclose(out[:delay], 0.0, atol=1e-12)
        scale = np.dot(out[delay:], speech[:-delay]) / np.dot(
            speech[:-delay], speech[:-delay]
        )
        np.testing.assert_allclose(out[delay:], scale * speech[:-delay], atol=1e-6)


def test_rir_delay_arguments_are_last():
    """Positional arguments of older callers keep their meaning."""
    import inspect

    params = list(inspect.signature(CommonPreprocessor.__init__).parameters)
    assert params[-2:] == ["rir_remove_delay", "rir_delay_per_channel"]
    # the arguments before it keep the order they had without it
    assert params[params.index("rir_apply_prob") + 1] == "noise_scp"


@pytest.mark.parametrize("fs, expected_delay", [(16000, 40), (0, 20)])
def test_rir_at_another_rate_is_resampled_to_fs(tmp_path, fs, expected_delay):
    """An 8 kHz RIR on 16 kHz speech: with fs, its 20-sample delay becomes 40."""
    import soundfile

    if fs:
        pytest.importorskip("resampy")  # librosa's kaiser_fast (espnet[egs2])

    rir = np.zeros(64)
    rir[20] = 1.0
    wav = tmp_path / "rir8k.wav"
    soundfile.write(wav, rir, 8000, subtype="FLOAT")
    (tmp_path / "rir.scp").write_text(f"rir1 {wav}\n")
    preprocessor = CommonPreprocessor(
        train=True, rir_scp=str(tmp_path / "rir.scp"), rir_apply_prob=1.0, fs=fs
    )
    rng = np.random.default_rng(0)
    speech = 0.1 * rng.standard_normal(1600)
    out = preprocessor("utt1", {"speech": speech.copy()})["speech"].reshape(-1)
    corr = [np.dot(out[k:], speech[: len(speech) - k]) for k in range(64)]
    assert int(np.argmax(corr)) == expected_delay


@pytest.mark.parametrize("per_channel, expected", [(False, [0, 20]), (True, [0, 0])])
def test_rir_delay_of_a_multichannel_rir(tmp_path, per_channel, expected):
    """A two-channel RIR with peaks at samples 10 and 30.

    One shift (the overall peak) keeps the 20-sample difference between the
    channels; per channel, both channels are aligned.
    """
    import soundfile

    rir = np.zeros((64, 2))
    rir[10, 0] = 1.0
    rir[30, 1] = 0.9
    wav = tmp_path / "rir2ch.wav"
    soundfile.write(wav, rir, 16000, subtype="FLOAT")
    (tmp_path / "rir.scp").write_text(f"rir1 {wav}\n")
    preprocessor = CommonPreprocessor(
        train=True,
        rir_scp=str(tmp_path / "rir.scp"),
        rir_apply_prob=1.0,
        rir_remove_delay=True,
        rir_delay_per_channel=per_channel,
    )
    rng = np.random.default_rng(0)
    speech = 0.1 * rng.standard_normal(1600)
    out = preprocessor("utt1", {"speech": speech.copy()})["speech"]
    assert out.shape == (1600, 2)
    shifts = []
    for ch in range(2):
        corr = [np.dot(out[k:, ch], speech[: 1600 - k]) for k in range(64)]
        shifts.append(int(np.argmax(corr)))
    assert shifts == expected


@pytest.mark.parametrize(
    "speech_segment, fs, expected",
    [
        (8000, None, 8000),
        (24000, None, 24000),
        (32000, None, 32000),
        # given at sample_rate=16000, scaled to the rate of the utterance
        (24000, 48000, 72000),
        (24000, 8000, 12000),
    ],
)
def test_enh_preprocessor_crops_to_speech_segment(speech_segment, fs, expected):
    preprocessor = EnhPreprocessor(
        train=True, sample_rate=16000, speech_segment=speech_segment
    )
    speech = np.random.default_rng(0).uniform(-0.1, 0.1, 80000).astype(np.float32)
    data = {"speech_mix": speech, "speech_ref1": speech / 2}
    if fs is not None:
        data["fs"] = np.array(fs)

    out = preprocessor("utt", data)

    assert out["speech_mix"].shape == (expected,)
    np.testing.assert_allclose(out["speech_ref1"], out["speech_mix"] / 2, rtol=1e-5)


def test_enh_preprocessor_keeps_audio_shorter_than_speech_segment(caplog):
    preprocessor = EnhPreprocessor(train=True, sample_rate=16000, speech_segment=24000)
    speech = np.random.default_rng(0).uniform(-0.1, 0.1, 20000).astype(np.float32)

    with caplog.at_level(logging.WARNING):
        out = preprocessor("utt", {"speech_mix": speech, "speech_ref1": speech})

    assert out["speech_mix"].shape == (20000,)
    assert "is not cropped due to its short length" in caplog.text


def test_common_preprocessor_invalid_noise_db_range(tmp_path):
    noise_scp = tmp_path / "noise.scp"
    noise_scp.write_text("n1 dummy.wav\n")
    with pytest.raises(ValueError, match="Format error: '1_2_3'"):
        CommonPreprocessor(
            train=True,
            noise_scp=str(noise_scp),
            noise_db_range="1_2_3",
        )


@pytest.mark.parametrize(
    "preprocessor_class", [S2TPreprocessor, S2TCTCPreprocessor], ids=["s2t", "s2t_ctc"]
)
@pytest.mark.parametrize(
    "speech_length, n_in, n_out",
    [(1, 8000, 16000), (1, 40000, 16000), (None, 8000, 8000), (None, 40000, 40000)],
)
def test_s2t_preprocessor_speech_length_none_keeps_the_length(
    preprocessor_class, speech_length, n_in, n_out
):
    preprocessor = preprocessor_class(
        train=False,
        token_type="word",
        token_list=[
            "<unk>",
            "hello",
            "<notimestamps>",
            "<0.00>",
            "<30.00>",
            "<nolang>",
        ],
        speech_length=speech_length,
    )
    speech = np.random.default_rng(0).standard_normal(n_in).astype(np.float32)
    out = preprocessor("utt", {"speech": speech})
    assert out["speech"].shape[0] == n_out
    np.testing.assert_array_equal(
        out["speech"].reshape(-1)[: min(n_in, n_out)], speech[:n_out]
    )


class _CountingPaths:
    """A list of paths that counts how many of them are read."""

    def __init__(self, paths):
        self.paths = paths
        self.num_reads = 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        self.num_reads += 1
        return path


_SPEECH = np.ones((1, 100))


@pytest.mark.parametrize(
    "read",
    [
        lambda paths: CommonPreprocessor._convolve_rir(None, _SPEECH, 1.0, paths)[1],
        lambda paths: CommonPreprocessor._add_noise(None, _SPEECH, 1.0, paths, 0, 0)[1],
        lambda paths: SpkPreprocessor._convolve_rir(None, _SPEECH, paths)[1],
        lambda paths: SpkPreprocessor._load_noise(None, _SPEECH, 0.0, paths, 0, 0),
        lambda paths: LIDPreprocessor._convolve_rir(None, _SPEECH, paths)[1],
        lambda paths: LIDPreprocessor._load_noise(None, _SPEECH, 0.0, paths, 0, 0),
        lambda paths: HuBERTCollateFn._read_rir_audio_(
            SimpleNamespace(rir_paths=paths, rirs={})
        ),
        lambda paths: HuBERTCollateFn._read_noise_audio_(
            SimpleNamespace(noise_paths=paths, noises={})
        ),
    ],
)
def test_rir_and_noise_choice_reads_one_path(tmp_path, read):
    """One path is read, and it is the one np.random.choice(paths) returns."""
    paths = []
    for i in range(10):
        paths.append(str(tmp_path / f"{i}.wav"))
        audio = np.zeros(100)
        audio[i] = 0.5  # the position of the peak identifies the file
        soundfile.write(paths[-1], audio, 16000)

    for seed in range(5):
        np.random.seed(seed)
        expected = paths.index(np.random.choice(paths))
        counting = _CountingPaths(paths)
        np.random.seed(seed)
        audio = read(counting)
        assert int(np.argmax(np.abs(audio))) == expected
        assert counting.num_reads == 1


@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize(
    "value, low, high", [("0.5", 0.5, 0.5), (0.5, 0.5, 0.5), ("0.5_0.9", 0.5, 0.9)]
)
def test_enh_preprocessor_speech_volume_normalize(train, value, low, high):
    preprocessor = EnhPreprocessor(train=train, speech_volume_normalize=value)
    speech = np.random.default_rng(0).uniform(-0.1, 0.1, 8000).astype(np.float32)

    out = preprocessor("utt", {"speech_mix": speech, "speech_ref1": speech / 2})

    peak = np.abs(out["speech_mix"]).max()
    assert low - 1e-6 <= peak <= high + 1e-6
    # the references are scaled by the same factor as the mixture
    np.testing.assert_allclose(out["speech_ref1"], out["speech_mix"] / 2, rtol=1e-5)


def test_enh_preprocessor_invalid_speech_volume_normalize():
    with pytest.raises(ValueError, match="Format error"):
        EnhPreprocessor(train=True, speech_volume_normalize="0.1_0.5_1.0")
