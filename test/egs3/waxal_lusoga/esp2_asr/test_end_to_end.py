"""End-to-end test of the WAXAL Lusoga data preparation on tiny synthetic data.

Three parquet files and a v2 split map are written in the corpus layout, the
pins are pointed at their sha256, and the real builder builds the manifests;
the Dataset then reads clips back. Each filter step is hit once: a clip with
no v2 split (step 1), a second transcript of the same audio (step 2), a
character outside ``a-z ' 0-9`` (step 4b) and a test transcript that also
occurs in validation (test-in-valid).
"""

import csv
import hashlib
import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from egs3.waxal_lusoga.esp2_asr.dataset import builder
from egs3.waxal_lusoga.esp2_asr.dataset.dataset import WaxalLusogaDataset
from egs3.waxal_lusoga.esp2_asr.dataset.filters import (
    calculate_speaking_rate,
    normalize,
)

RATE = 16000
DURATION_S = 0.5
FILES = {
    "train": "data/ASR/sog/sog-train-00000.parquet",
    "validation": "data/ASR/sog/sog-validation-00000.parquet",
    "test": "data/ASR/sog/sog-test-00000.parquet",
}
# (id, speaker, text, v2 split or None, audio seed). Every text has the same
# length and every clip the same duration, so all speaking rates are equal.
CLIPS = [
    ("sog_1", "spk_a", "abcde fghij", "train", 1),
    ("sog_2", "spk_a", "klmno pqrst", "train", 2),
    ("sog_3", "spk_b", "uvwxy zabcd", "train", 3),
    ("sog_4", "spk_b", "efghi jklmn", "train", 3),  # same audio as sog_3
    ("sog_5", "spk_b", "opqrs tuvwé", "train", 5),  # é: step 4b
    ("sog_6", "spk_x", "xyzab cdefg", None, 6),  # not in the v2 map
    ("sog_7", "spk_c", "hijkl mnopq", "validation", 7),
    ("sog_8", "spk_d", "rstuv wxyza", "test", 8),
    ("sog_9", "spk_d", "Hijkl mnopq.", "test", 9),  # validation text
]


def wav_bytes(seed: int) -> bytes:
    """Return a short mono 16 kHz WAV of noise, distinct per seed."""
    samples = np.random.default_rng(seed).uniform(-0.1, 0.1, int(RATE * DURATION_S))
    buf = io.BytesIO()
    sf.write(buf, samples, RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """Write the synthetic corpus and pin the builder to it."""
    src = tmp_path / "corpus"
    for split, rel in FILES.items():
        rows = [c for c in CLIPS if (c[3] or "train") == split]
        table = pa.Table.from_pylist(
            [
                dict(
                    id=cid,
                    speaker_id=spk,
                    transcription=text,
                    audio=dict(bytes=wav_bytes(seed), path=f"{cid}.wav"),
                )
                for cid, spk, text, _, seed in rows
            ]
        )
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, src / rel, row_group_size=2)
    split_map = src / builder.SPLIT_MAP
    split_map.parent.mkdir(parents=True, exist_ok=True)
    with split_map.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "v2_split"])
        writer.writerows([c[0], c[3]] for c in CLIPS if c[3])

    pins = {
        rel: hashlib.sha256((src / rel).read_bytes()).hexdigest()
        for rel in [*FILES.values(), builder.SPLIT_MAP]
    }
    monkeypatch.setattr(builder, "PINNED_SHA256", pins)
    monkeypatch.setattr(builder, "PINNED_FILES", list(pins))
    monkeypatch.setattr(
        builder, "PINNED_SIZE", {rel: (src / rel).stat().st_size for rel in pins}
    )
    monkeypatch.setattr(builder, "PARQUET_FILES", list(FILES.values()))
    rate = calculate_speaking_rate(normalize(CLIPS[0][2]), DURATION_S)
    low, high = (float(f) * rate for f in builder._CFG["rate_band_factors"])
    monkeypatch.setitem(
        builder._CFG, "expected_rate_band", [round(low, 2), round(high, 2)]
    )
    monkeypatch.delenv(str(builder._CFG["source_env_var"]), raising=False)
    return src


def test_build_then_read(tmp_path, corpus):
    out = tmp_path / "manifests"
    lusoga = builder.WaxalLusogaBuilder()
    kwargs = dict(recipe_dir=tmp_path, source_dir=corpus, manifest_dir=out)
    assert lusoga.is_source_prepared(**kwargs)
    assert not lusoga.is_built(**kwargs)
    lusoga.build(num_workers=1, **kwargs)
    assert lusoga.is_built(**kwargs)

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["all_checks_pass"]
    removed = (out / "removed.tsv").read_text(encoding="utf-8")
    for clip_id in ("sog_4", "sog_5", "sog_9"):
        assert clip_id in removed
    assert "sog_6" not in removed  # step 1 drops it before the filters

    ids = {
        split: WaxalLusogaDataset(
            split, recipe_dir=tmp_path, manifest_dir=out, source_dir=corpus
        ).keys()
        for split in ("train_clean", "valid_clean", "test_clean", "test_official")
    }
    assert ids == {
        "train_clean": ["sog_1", "sog_2", "sog_3"],
        "valid_clean": ["sog_7"],
        "test_clean": ["sog_8"],
        "test_official": ["sog_8", "sog_9"],
    }

    test = WaxalLusogaDataset(
        "test_official", recipe_dir=tmp_path, manifest_dir=out, source_dir=corpus
    )
    item = test[1]
    assert item["text"] == "hijkl mnopq"
    assert item["speech"].dtype == np.float32
    assert item["speech"].shape == (int(RATE * DURATION_S),)
    expected, _ = sf.read(io.BytesIO(wav_bytes(9)), dtype="float32")
    np.testing.assert_array_equal(item["speech"], expected)


def test_dataset_finds_the_source_like_the_builder(tmp_path, corpus, monkeypatch):
    out = tmp_path / "manifests"
    builder.WaxalLusogaBuilder().build(
        recipe_dir=tmp_path, source_dir=corpus, manifest_dir=out, num_workers=1
    )
    env_var = str(builder._CFG["source_env_var"])
    # No source_dir and no environment variable: <recipe>/download, which is
    # empty here (build_info.json records no local path to fall back on).
    with pytest.raises(FileNotFoundError, match="download"):
        WaxalLusogaDataset("valid_clean", recipe_dir=tmp_path, manifest_dir=out)
    monkeypatch.setenv(env_var, str(corpus))
    dataset = WaxalLusogaDataset("valid_clean", recipe_dir=tmp_path, manifest_dir=out)
    assert dataset.source_root == corpus.resolve()
    assert dataset[0]["text"] == "hijkl mnopq"


def test_build_with_other_preprocessing_is_not_reused(tmp_path, corpus, monkeypatch):
    out = tmp_path / "manifests"
    lusoga = builder.WaxalLusogaBuilder()
    kwargs = dict(recipe_dir=tmp_path, source_dir=corpus, manifest_dir=out)
    lusoga.build(num_workers=1, **kwargs)
    assert lusoga.is_built(**kwargs)
    info = json.loads((out / builder.BUILD_INFO).read_text(encoding="utf-8"))
    assert info["preprocessing_sha256"] == builder.compute_preprocessing_fingerprint()

    # A changed filter setting: the old manifests are stale, and the build
    # refuses to overwrite them.
    low, high = builder._CFG["expected_rate_band"]
    monkeypatch.setitem(builder._CFG, "expected_rate_band", [low, high + 1])
    assert info["preprocessing_sha256"] != builder.compute_preprocessing_fingerprint()
    assert not lusoga.is_built(**kwargs)
    with pytest.raises(FileExistsError, match="current preprocessing"):
        lusoga.build(num_workers=1, **kwargs)

    # A new build version (a changed rule) makes it stale as well.
    monkeypatch.setitem(builder._CFG, "expected_rate_band", [low, high])
    assert lusoga.is_built(**kwargs)
    monkeypatch.setattr(builder, "BUILD_VERSION", builder.BUILD_VERSION + 1)
    assert not lusoga.is_built(**kwargs)


def test_source_check_is_cheap_and_hashes_are_checked_before_use(tmp_path, corpus):
    lusoga = builder.WaxalLusogaBuilder()
    kwargs = dict(
        recipe_dir=tmp_path, source_dir=corpus, manifest_dir=tmp_path / "manifests"
    )
    split_map = corpus / builder.SPLIT_MAP
    data = split_map.read_bytes()

    # Wrong size: not prepared.
    split_map.write_bytes(data + b"x")
    assert not lusoga.is_source_prepared(**kwargs)

    # Same size, other content: the cheap check passes, but prepare_source and
    # build check the sha256, refuse the file and do not overwrite it.
    changed = data[:-2] + (b"x" if data[-2:-1] != b"x" else b"y") + data[-1:]
    split_map.write_bytes(changed)
    assert lusoga.is_source_prepared(**kwargs)
    with pytest.raises(RuntimeError, match="do not match the pin"):
        lusoga.prepare_source(**kwargs)
    with pytest.raises(FileNotFoundError, match="sha256"):
        lusoga.build(num_workers=1, **kwargs)
    assert split_map.read_bytes() == changed
    assert not (tmp_path / "manifests").exists()
