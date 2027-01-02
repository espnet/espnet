import numpy as np
import pytest
import torch

from espnet3.systems.snoar.src.data.manifest import (
    describe_recordings,
    list_audio,
    read_manifest,
    write_manifest,
)
from espnet3.systems.snoar.src.data.noisy import (
    ManifestBuilder,
    NoisyCropDataset,
    UtteranceDataset,
    make_item_rng,
)
from espnet3.systems.snoar.src.data.vad import harvest_noise

from ...conftest import FS


def _manifest(wav_dir, tmp_path):
    rows = describe_recordings(list_audio(wav_dir))
    path = tmp_path / "rec.jsonl"
    write_manifest(rows, path)
    return rows, path


def test_noisy_crops_with_noise_pool(wav_dir, tmp_path):
    rows, path = _manifest(wav_dir, tmp_path)
    pool = harvest_noise(rows, vad="energy", fs=FS)
    assert pool and all(r["end"] - r["start"] >= int(0.3 * FS) for r in pool)
    write_manifest(pool, tmp_path / "pool.jsonl")
    ds = NoisyCropDataset(
        str(path),
        segment_seconds=1.0,
        noise_pool=str(tmp_path / "pool.jsonl"),
        noise_level="snr",
        noise_snr=[5, 5],
    )
    item = ds[0]
    assert item["speech_mix"].shape == (FS,) and item["noise2"].shape == (FS,)
    snr = 10 * np.log10(np.sum(item["speech_mix"] ** 2) / np.sum(item["noise2"] ** 2))
    assert snr == pytest.approx(5.0, abs=0.01)
    det = NoisyCropDataset(str(path), segment_seconds=1.0, deterministic=True)
    assert np.array_equal(det[1]["speech_mix"], det[1]["speech_mix"])


def test_utterances_and_manifest_errors(wav_dir, tmp_path):
    _, path = _manifest(wav_dir, tmp_path)
    utt = UtteranceDataset(str(path))[0]
    assert utt["utt_id"] == "rec0" and len(utt["speech"]) == int(1.5 * FS)
    with pytest.raises(ValueError, match="no `speech_ref`"):
        NoisyCropDataset(str(path), with_refs=True)
    with pytest.raises(ValueError, match="noise_level"):
        NoisyCropDataset(str(path), noise_level="loud")
    with pytest.raises(FileNotFoundError):
        read_manifest(tmp_path / "missing.jsonl")
    with pytest.raises(ValueError, match="expects 8000 Hz"):
        UtteranceDataset(str(path), fs=8000)[0]


def test_make_item_rng_deterministic_repeats():
    a = make_item_rng(3, deterministic=True).integers(1 << 30, size=4)
    b = make_item_rng(3, deterministic=True).integers(1 << 30, size=4)
    c = make_item_rng(4, deterministic=True).integers(1 << 30, size=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_make_item_rng_random_draws_follow_the_torch_seed():
    def draws():
        return [make_item_rng(3, deterministic=False).integers(1 << 30) for _ in "ab"]

    torch.manual_seed(0)
    first = draws()
    assert first[0] != first[1]  # the same item gets a new crop next epoch
    torch.manual_seed(0)
    assert draws() == first  # reproducible under a fixed training seed
    torch.manual_seed(1)
    assert draws() != first


def test_manifest_builder_reports_a_missing_manifest(tmp_path):
    builder = ManifestBuilder()
    present = tmp_path / "rec.jsonl"
    present.write_text('{"audio": "x.wav"}\n')
    assert builder.is_source_prepared(manifest=str(present))
    assert builder.is_source_prepared()  # nothing configured, nothing to check
    assert builder.is_built() and builder.build() is None
    missing = tmp_path / "none.jsonl"
    assert not builder.is_source_prepared(manifest=str(missing))
    with pytest.raises(FileNotFoundError, match="espnet3 snoar manifest") as e:
        builder.prepare_source(manifest=str(missing))
    assert str(missing) in str(e.value)
