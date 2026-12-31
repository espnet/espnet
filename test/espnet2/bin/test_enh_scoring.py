from argparse import ArgumentParser

import numpy as np
import pytest
from scipy.signal import lfilter

from espnet2.bin.enh_scoring import get_parser, main, scoring
from espnet2.fileio.sound_scp import SoundScpWriter


def test_get_parser():
    assert isinstance(get_parser(), ArgumentParser)


def test_main():
    with pytest.raises(SystemExit):
        main()


@pytest.fixture
def spk_scp(tmp_path):
    p = tmp_path / "wav.scp"
    w = SoundScpWriter(tmp_path / "data", p)
    w["a"] = 16000, np.random.randint(-100, 100, (160000,), dtype=np.int16)
    w["b"] = 16000, np.random.randint(-100, 100, (80000,), dtype=np.int16)
    return str(p)


@pytest.mark.parametrize("flexible_numspk", [True, False])
@pytest.mark.parametrize("is_tse", [True, False])
def test_scoring(tmp_path, spk_scp, flexible_numspk, is_tse):
    scoring(
        output_dir=str(tmp_path / "output"),
        dtype="float32",
        log_level="INFO",
        key_file=spk_scp,
        ref_scp=[spk_scp],
        inf_scp=[spk_scp],
        ref_channel=0,
        flexible_numspk=flexible_numspk,
        is_tse=is_tse,
        use_dnsmos=False,
        dnsmos_args={
            "mode": "local",
            "auth_key": "",
            "primary_model": "",
            "p808_model": "",
        },
        use_pesq=False,
    )


def test_scoring_pesq_keeps_sample_rate(tmp_path, monkeypatch):
    # Audio above 16 kHz is resampled for PESQ only. The other metrics, and the
    # PESQ of the following speakers and utterances, must still see the original
    # sample rate.
    import sys
    import types

    pesq_calls = []

    class PesqError:
        NO_UTTERANCES_DETECTED = -2
        RETURN_VALUES = 1

    def fake_pesq(fs, ref, deg, mode, on_error=None):
        pesq_calls.append((fs, len(ref), len(deg), mode))
        return 1.0

    monkeypatch.setitem(
        sys.modules,
        "pesq",
        types.SimpleNamespace(PesqError=PesqError, pesq=fake_pesq),
    )
    stoi_rates = []

    def fake_stoi(ref, deg, fs_sig, extended=False):
        stoi_rates.append(fs_sig)
        return 0.5

    monkeypatch.setattr("espnet2.bin.enh_scoring.stoi", fake_stoi)

    def fake_bss_eval_sources(ref, inf, compute_permutation=True):
        # not what this test is about, and it takes seconds on this much audio
        zeros = np.zeros(len(ref))
        return zeros, zeros, zeros, np.arange(len(ref))

    monkeypatch.setattr(
        "espnet2.bin.enh_scoring.bss_eval_sources", fake_bss_eval_sources
    )

    scps = []
    for spk in range(2):
        p = tmp_path / f"spk{spk}.scp"
        w = SoundScpWriter(tmp_path / f"data{spk}", p)
        for key in ("a", "b"):
            w[key] = 48000, np.random.randint(-100, 100, (24000,), dtype=np.int16)
        w.close()
        scps.append(str(p))
    scoring(
        output_dir=str(tmp_path / "output"),
        dtype="float32",
        log_level="INFO",
        key_file=scps[0],
        ref_scp=scps,
        inf_scp=scps,
        ref_channel=0,
        flexible_numspk=False,
        is_tse=True,
        use_dnsmos=False,
        dnsmos_args={},
        use_pesq=True,
    )

    # 2 utterances x 2 speakers
    assert pesq_calls == [(16000, 8000, 8000, "wb")] * 4
    assert stoi_rates == [48000] * 8


@pytest.mark.parametrize(
    "num_ref, num_inf, missing, expected",
    [
        (2, 3, None, ["inf0", "inf1"]),
        # no estimate is left for the third reference
        (3, 2, None, ["inf0", "inf1", None]),
        (2, 1, None, ["inf0", None]),
        # the first estimate file lacks the utterance
        (2, 3, 0, ["inf2", "inf1"]),
    ],
)
def test_scoring_flexible_numspk(tmp_path, num_ref, num_inf, missing, expected):
    # Low-frequency signals with a changing level, as in speech. White noise
    # does not show a wrong assignment.
    rng = np.random.default_rng(8)
    signals = np.cumsum(rng.standard_normal((3, 4000)), axis=1)
    signals = signals / signals.std(axis=1, keepdims=True)
    signals = signals * np.repeat(rng.uniform(100, 3000, (3, 10)), 400, axis=1)
    scps = {}
    for name, num in (("ref", num_ref), ("inf", num_inf)):
        scps[name] = []
        for spk in range(num):
            p = tmp_path / f"{name}{spk}.scp"
            w = SoundScpWriter(tmp_path / f"{name}{spk}", p)
            key = "b" if name == "inf" and spk == missing else "a"
            signal = signals[spk]
            if name == "inf":
                # estimate i is reference i with a part of the other speakers
                signal = signal + 0.3 * (signals[:num_ref].sum(axis=0) - signal)
            w[key] = 8000, signal.astype(np.int16)
            w.close()
            scps[name].append(str(p))
    (tmp_path / "keys").write_text("a\n")
    out = tmp_path / "output"

    scoring(
        output_dir=str(out),
        dtype="float32",
        log_level="INFO",
        key_file=str(tmp_path / "keys"),
        ref_scp=scps["ref"],
        inf_scp=scps["inf"],
        ref_channel=0,
        flexible_numspk=True,
        is_tse=False,
        use_dnsmos=False,
        dnsmos_args={},
        use_pesq=False,
    )

    num_diff = num_ref - (num_inf - (missing is not None))
    assert (out / "num_missing_spk").read_text() == f"a {max(num_diff, 0)}\n"
    assert (out / "num_extra_spk").read_text() == f"a {max(-num_diff, 0)}\n"
    assert not (out / f"SI_SNR_spk{num_ref + 1}").exists()
    for spk, name in enumerate(expected):
        si_snr = (out / f"SI_SNR_spk{spk + 1}").read_text().split()
        wav_spk = (out / f"wav_spk{spk + 1}").read_text().split()
        if name is None:
            # a missing speaker has files without a line for this utterance
            assert si_snr == wav_spk == []
        else:
            assert si_snr[0] == "a"
            assert wav_spk[1].startswith(str(tmp_path / name))


@pytest.mark.parametrize("speakers, seed", [([2, 0], 3), ([1], 1)])
def test_scoring_flexible_numspk_assignment(tmp_path, speakers, seed):
    # The estimates contain the other speakers at -10 dB. With low-frequency
    # signals, as in speech, the constant padding of the missing estimates can
    # reach a higher SIR than a real estimate.
    rng = np.random.default_rng(seed)
    noise = lfilter([1], [1, -1.8, 0.83], rng.standard_normal((3, 8800)))[:, 800:]
    ref = noise * np.repeat(rng.random((3, 10)) ** 2 + 0.05, 800, axis=1)
    ref *= 3000 / ref.std(axis=1, keepdims=True)
    inf = [ref[i] + 0.224 * (ref.sum(axis=0) - ref[i]) for i in speakers]

    scps = {}
    for name, signals in (("ref", ref), ("inf", inf)):
        scps[name] = []
        for spk, signal in enumerate(signals):
            p = tmp_path / f"{name}{spk}.scp"
            w = SoundScpWriter(tmp_path / f"{name}{spk}", p)
            w["a"] = 8000, signal.astype(np.int16)
            w.close()
            scps[name].append(str(p))
    out = tmp_path / "output"

    scoring(
        output_dir=str(out),
        dtype="float32",
        log_level="INFO",
        key_file=scps["ref"][0],
        ref_scp=scps["ref"],
        inf_scp=scps["inf"],
        ref_channel=0,
        flexible_numspk=True,
        is_tse=False,
        use_dnsmos=False,
        dnsmos_args={},
        use_pesq=False,
    )

    for spk in range(3):
        wav_spk = (out / f"wav_spk{spk + 1}").read_text().split()
        if spk in speakers:
            assert wav_spk[1].startswith(str(tmp_path / f"inf{speakers.index(spk)}"))
            assert float((out / f"SI_SNR_spk{spk + 1}").read_text().split()[1]) > 5
        else:
            assert wav_spk == []
