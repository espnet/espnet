import numpy as np
import pytest
import soundfile as sf

from espnet3.systems.snoar.src.data.manifest import (
    concatenate_with_crossfade,
    describe_recordings,
    format_blob_path,
    read_audio,
)

from ...conftest import FS


def test_crossfade_fills_length():
    out = concatenate_with_crossfade(
        [np.ones(300), np.ones(300), np.ones(300)], 800, fade=40
    )
    assert (
        out.shape == (800,) and np.allclose(out[:300], 1) and np.all(out > 0.99 - 1e-6)
    )


def test_read_audio_from_blob_byte_range(tmp_path):
    rng = np.random.default_rng(0)
    clips = [rng.uniform(-0.5, 0.5, n).astype(np.float32) for n in (1600, 2400)]
    blob, ranges = tmp_path / "blob_0.bin", []
    with open(blob, "wb") as f:
        for i, c in enumerate(clips):
            one = tmp_path / f"c{i}.flac"
            sf.write(one, c, FS, subtype="PCM_16")
            data = one.read_bytes()
            ranges.append((f.tell(), f.tell() + len(data)))
            f.write(data)
    for c, (s0, s1) in zip(clips, ranges):
        x = read_audio(format_blob_path(blob, s0, s1), 100, 900, fs=FS)
        np.testing.assert_allclose(x, c[100:900], atol=1 / 2**14)


def _write_wavs(tmp_path, names):
    paths = []
    for name in names:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, np.zeros(800, np.float32), FS)
        paths.append(p)
    return paths


def test_describe_recordings_makes_repeated_stems_unique(tmp_path):
    files = _write_wavs(tmp_path, ["a/utt.wav", "b/utt.wav", "c/other.wav"])
    rows = describe_recordings(files)
    assert [r["id"] for r in rows] == ["utt", "utt_1", "other"]
    assert rows[1]["audio"] == str(files[1].resolve())
    assert rows[0]["num_samples"] == 800 and rows[0]["sample_rate"] == FS
    explicit = describe_recordings(files, ids=["x", "y", "z"])
    assert [r["id"] for r in explicit] == ["x", "y", "z"]


def test_describe_recordings_rejects_bad_explicit_ids(tmp_path):
    files = _write_wavs(tmp_path, ["a.wav", "b.wav"])
    with pytest.raises(ValueError, match="got 1 ids for 2 files"):
        describe_recordings(files, ids=["only"])
    with pytest.raises(ValueError, match="recording ids must be unique"):
        describe_recordings(files, ids=["same", "same"])
