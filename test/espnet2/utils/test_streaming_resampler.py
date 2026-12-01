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
