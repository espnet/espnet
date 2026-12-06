"""Tests for `espnet3.bin.speechlm.prepare_length_stats`."""

import json

import pytest

from espnet3.bin.speechlm.prepare_length_stats import get_parser, run, save_stats


def test_save_stats_writes_jsonl_and_rejects_empty(tmp_path):
    out = tmp_path / "stats_dialogue_demo.jsonl"
    save_stats({("dialogue", "demo", "u1"): 12, ("dialogue", "demo", "u2"): 24}, out)
    records = [
        json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()
    ]
    assert records == [{"u1": 12}, {"u2": 24}]

    with pytest.raises(ValueError, match="No examples found"):
        save_stats({}, tmp_path / "empty.jsonl")


def test_run_rejects_conflicting_stats_sources(tmp_path):
    cfg = tmp_path / "train.yaml"
    cfg.write_text("job_type: speechlm\n", encoding="utf-8")
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text("{}", encoding="utf-8")
    b.write_text("{}", encoding="utf-8")

    args = get_parser().parse_args(
        [
            "--train-config",
            str(cfg),
            "--output-dir",
            str(tmp_path / "stats"),
            "--train-unregistered-specifier",
            f"dialogue:same:{a}",
            "--valid-unregistered-specifier",
            f"dialogue:same:{b}",
        ]
    )
    with pytest.raises(ValueError, match="Conflicting SpeechLM datasets"):
        run(args)
