from math import gcd

import numpy as np
import pytest
from scipy.signal import firwin, resample_poly


def resample_whole(audio, target, rate):
    """SciPy's whole-file reference with the VAD filter specification."""
    scale = max(target, rate) // gcd(target, rate)
    if scale == 1:
        return audio
    taps = firwin(64 * scale + 1, 0.96 / scale, window=("kaiser", 8.0))
    return resample_poly(audio, target, rate, window=taps.astype(np.float32))


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000])
def test_chunk_boundaries_and_filter_delay(rate):
    from espnet2.utils.streaming_resampler import StreamingResampler

    target = 16000
    rng = np.random.default_rng(0)
    audio = rng.normal(size=rate + 37).astype(np.float32)
    resampler = StreamingResampler(rate, target)
    chunks = []
    sent = received = 0
    while sent < len(audio):
        chunk = audio[sent : sent + rng.integers(1, 321)]
        result = resampler.resample_chunk(chunk)
        chunks.append(result)
        sent += len(chunk)
        received += len(result)
        held = sent / rate - received / target
        assert -1 / target < held <= resampler.delay_s + 1 / target

    chunks.append(resampler.resample_chunk(audio[:0], last=True))
    np.testing.assert_allclose(
        np.concatenate(chunks), resample_whole(audio, target, rate), atol=1e-6
    )


def test_downsampling_preserves_speech_band_and_rejects_alias():
    from espnet2.utils.streaming_resampler import StreamingResampler

    rate, target = 48000, 16000
    time = np.arange(rate) / rate
    # The 9.6 kHz component would alias to 6.4 kHz at the target rate.
    audio = np.sin(2 * np.pi * 1000 * time) + np.sin(2 * np.pi * 9600 * time)
    resampler = StreamingResampler(rate, target)
    result = resampler.resample_chunk(audio.astype(np.float32), last=True)
    # The middle 0.5 s contains an integer number of periods of each tone.
    spectrum = 2 * np.abs(np.fft.rfft(result[4000:12000])) / 8000
    assert spectrum[500] == pytest.approx(1.0, abs=0.002)
    assert spectrum[3200] < 0.001


@pytest.mark.parametrize("rate,target", [(6001, 2000), (1999, 4000)])
def test_coprime_rates_keep_only_filter_history(rate, target):
    from espnet2.utils.streaming_resampler import StreamingResampler

    rng = np.random.default_rng(7071)
    audio = rng.uniform(-1, 1, rate + 13).astype(np.float32)
    resampler = StreamingResampler(rate, target)
    parts = []
    sent = 0
    while sent < len(audio):
        chunk = audio[sent : sent + rng.integers(1, 200)]
        parts.append(resampler.resample_chunk(chunk))
        sent += len(chunk)
        # The centred filter spans twice the look-ahead, independent of the GCD.
        assert len(resampler.buffer) <= 2 * np.ceil(resampler.delay_s * rate) + 1
    parts.append(resampler.resample_chunk(audio[:0], last=True))
    result = np.concatenate(parts)
    one_chunk = StreamingResampler(rate, target).resample_chunk(audio, last=True)
    np.testing.assert_array_equal(result, one_chunk)
    expected = resample_whole(audio, target, rate)
    np.testing.assert_allclose(result, expected, rtol=0, atol=2e-5)


@pytest.mark.parametrize(
    "rate", [7350, 8000, 22050, 44100, 48000, 48001, 96001, 192001]
)
def test_shared_passband_matches_soxr_hq(rate):
    import soxr

    from espnet2.utils.streaming_resampler import StreamingResampler

    target = 16000
    time = np.arange(rate) / rate
    audio = sum(0.12 * np.sin(2 * np.pi * f * time) for f in (200, 1000, 2800))
    audio = audio.astype(np.float32)
    resampler = StreamingResampler(rate, target)
    boundaries = (np.arange(51) * rate + 25) // 50
    chunks = [
        resampler.resample_chunk(audio[start:end])
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]
    chunks.append(resampler.resample_chunk(audio[:0], last=True))
    actual = np.concatenate(chunks)
    expected = soxr.resample(audio, rate, target, quality="HQ")

    assert len(actual) == len(expected) == target
    # Compare their shared passband, away from start and flush transients.
    edge = target // 20
    np.testing.assert_allclose(
        actual[edge:-edge], expected[edge:-edge], rtol=0, atol=2e-5
    )
