"""Unit tests for `espnet3.systems.speechlm.src.dataloader.iterator`."""

import json

import pytest

pytest.importorskip("sortedcontainers")

from espnet3.systems.speechlm.src.dataloader.iterator import (  # noqa: E402
    DataIteratorFactory,
    _load_stats,
    _resample,
)


def test_load_stats_validates_positive_finite_integers(tmp_path):
    good = tmp_path / "good.jsonl"
    good.write_text('{"u1": 10}\n{"u2": 20.0}\n', encoding="utf-8")
    assert _load_stats(good, "dialogue", "ds") == {
        ("dialogue", "ds", "u1"): 10,
        ("dialogue", "ds", "u2"): 20,
    }

    for bad_line in (
        '{"u1": true}\n',
        '{"u1": -5}\n',
        '{"u1": 1.5}\n',
        '{"u1": "10"}\n',
    ):
        bad = tmp_path / "bad.jsonl"
        bad.write_text(bad_line, encoding="utf-8")
        with pytest.raises(ValueError):
            _load_stats(bad, "dialogue", "ds")


def test_resample_is_deterministic_for_same_seed():
    items = [f"u{i}" for i in range(10)]
    r1 = _resample(items, 1.5, seed=123)
    r2 = _resample(items, 1.5, seed=123)
    assert r1 == r2
    assert len(r1) == 15


def test_data_iterator_factory_builds_and_restores_state(tmp_path):
    dialogues = tmp_path / "dialogues.jsonl"
    dialogues.write_text(
        "".join(
            json.dumps({"example_id": f"u{i}", "messages": [["user", "text", f"m{i}"]]})
            + "\n"
            for i in range(4)
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "train.json"
    manifest.write_text(
        json.dumps(
            {
                "data_entry": [
                    {"name": "dialogue", "path": str(dialogues), "reader": "dialogue"}
                ],
                "samples": [f"u{i}" for i in range(4)],
            }
        ),
        encoding="utf-8",
    )
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    (stats_dir / "stats_dialogue_demo.jsonl").write_text(
        "".join(json.dumps({f"u{i}": 10}) + "\n" for i in range(4)),
        encoding="utf-8",
    )
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    state_file = state_dir / "train_0_1.json"

    factory = DataIteratorFactory(
        unregistered_specifier=[f"dialogue:demo:{manifest}:1.5"],
        stats_dir=stats_dir,
        loader_state=state_file,
        batchfy_method="pack",
        batch_size=20,
        num_workers=0,
        shuffle=True,
        save_loader_state=True,
        seed=42,
        collate_fn=lambda batch: batch,
    )
    assert state_file.is_file()
    batches = list(factory.build_iter(global_step=0, length=2))
    assert len(batches) == 2

    # Reloading from the saved state yields identical batch plan.
    restored = DataIteratorFactory(
        unregistered_specifier=[f"dialogue:demo:{manifest}:1.5"],
        stats_dir=stats_dir,
        loader_state=state_file,
        batchfy_method="pack",
        batch_size=20,
        num_workers=0,
        shuffle=True,
        seed=42,
        collate_fn=lambda batch: batch,
    )
    assert restored.batched_examples == factory.batched_examples
