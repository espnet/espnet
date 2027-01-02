"""Tests for the omniio dataset/builder of the ESC-50 recipe."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from omegaconf import OmegaConf

pytest.importorskip("omniio")
pytest.importorskip("duckdb")

from egs3.esc50.esp2_cls.dataset.omniio import Dataset, DatasetBuilder  # noqa: E402
from egs3.esc50.esp2_cls.src.system import ESC50System  # noqa: E402

# (file stem, fold, category): two clips in each of two folds
CLIPS = [
    ("1-100-A-0", 1, "dog"),
    ("1-101-A-14", 1, "chirping_birds"),
    ("2-200-A-0", 2, "dog"),
    ("2-201-A-36", 2, "vacuum_cleaner"),
]
SOURCE_RATE = 44100


def _write_source(root: Path) -> None:
    """Write a toy ESC-50 tree: esc50.csv and 5 s 44.1 kHz clips."""
    (root / "meta").mkdir(parents=True)
    (root / "audio").mkdir()
    lines = ["filename,fold,target,category,esc10,src_file,take"]
    for stem, fold, category in CLIPS:
        lines.append(f"{stem}.wav,{fold},0,{category},False,0,A")
        # 440 Hz is far below the 8 kHz Nyquist of the 16 kHz output.
        time = np.arange(5 * SOURCE_RATE) / SOURCE_RATE
        wav = (0.5 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        sf.write(root / "audio" / f"{stem}.wav", wav, SOURCE_RATE, subtype="PCM_16")
    (root / "meta" / "esc50.csv").write_text("\n".join(lines) + "\n")


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """Return (recipe_dir, source_dir, dump_root) with a toy corpus."""
    for name in ("OMNIIO_DUMP_ROOT", "ESC50", "ESC50_FOLD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ESC50_OUTPUT", str(tmp_path / "out"))
    source = tmp_path / "ESC-50"
    _write_source(source)
    return tmp_path / "recipe", source, tmp_path / "dump"


def _build(corpus):
    recipe, source, dump = corpus
    DatasetBuilder().build(
        recipe_dir=recipe, source_dir=source, dump_root=dump, num_workers=0
    )


def test_build_then_is_built(corpus):
    recipe, _, dump = corpus
    builder = DatasetBuilder()
    assert not builder.is_built(recipe_dir=recipe, dump_root=dump)
    _build(corpus)
    assert builder.is_built(recipe_dir=recipe, dump_root=dump)


def test_finished_dump_needs_no_source(corpus):
    recipe, _, dump = corpus
    _build(corpus)
    # No source_dir and no $ESC50: the dump alone is enough.
    assert DatasetBuilder().is_source_prepared(recipe_dir=recipe, dump_root=dump)


@pytest.mark.parametrize(
    "split, fold, expected",
    [
        ("valid", 1, ["1-100-A-0", "1-101-A-14"]),
        ("test", 2, ["2-200-A-0", "2-201-A-36"]),
        ("train", 1, ["2-200-A-0", "2-201-A-36"]),
        ("train", 2, ["1-100-A-0", "1-101-A-14"]),
    ],
)
def test_folds(corpus, split, fold, expected):
    _, _, dump = corpus
    _build(corpus)
    ds = Dataset(split=split, fold=fold, dump_root=dump)
    assert ds.keys() == expected


def test_items_are_resampled_with_underscored_labels(corpus):
    _, source, dump = corpus
    _build(corpus)
    ds = Dataset(split="valid", fold=1, dump_root=dump)
    item = ds[1]
    assert item["label"] == "chirping_birds"
    assert item["speech"].dtype == np.float32
    assert item["speech"].shape == (5 * 16000,)
    raw, _ = sf.read(source / "audio" / "1-101-A-14.wav", dtype="float32")
    # The tone is in band, so its energy survives resampling.
    assert np.isclose(item["speech"].std(), raw.std(), rtol=0.02)


def test_prepare_labels_from_dump_without_overwriting_raw_manifests(corpus):
    recipe, _, dump = corpus
    manifest = corpus[0].parent / "out" / "fold1" / "manifest" / "train.tsv"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("original raw manifest\n")
    _build(corpus)
    assert manifest.read_text() == "original raw manifest\n"
    assert not (manifest.parent / "valid.tsv").exists()

    data_root = manifest.parent.parent
    system = ESC50System(
        training_config=OmegaConf.create(
            {
                "exp_dir": str(recipe / "exp"),
                "prepare_labels": {
                    "save_path": str(data_root),
                    "filename": "token_list",
                    "label_source": {
                        "_target_": (
                            "egs3.esc50.esp2_cls.dataset.omniio.dataset."
                            "iter_training_labels"
                        ),
                        "dump_root": str(dump),
                    },
                    "add_symbol": ["<unk>:-1"],
                },
            }
        )
    )
    system.prepare_labels()
    assert (data_root / "token_list").read_text().splitlines() == [
        "dog",
        "vacuum_cleaner",
        "<unk>",
    ]
    assert manifest.read_text() == "original raw manifest\n"


def test_prepare_labels_rejects_empty_training_split(corpus, monkeypatch):
    _build(corpus)
    monkeypatch.setenv("ESC50_FOLD", "2")
    monkeypatch.setattr("egs3.esc50.esp2_cls.src.system.call", lambda _: iter(()))
    system = ESC50System(
        training_config=OmegaConf.create(
            {
                "exp_dir": str(corpus[0] / "exp"),
                "prepare_labels": {
                    "save_path": str(corpus[0] / "labels"),
                    "filename": "token_list",
                    "label_source": {
                        "_target_": (
                            "egs3.esc50.esp2_cls.dataset.omniio.dataset."
                            "iter_training_labels"
                        ),
                        "dump_root": str(corpus[2]),
                    },
                },
            }
        )
    )
    with pytest.raises(RuntimeError, match="No label found"):
        system.prepare_labels()


def test_rejects_unknown_split(corpus):
    with pytest.raises(ValueError, match="split"):
        Dataset(split="dev", fold=1, dump_root=corpus[2])
