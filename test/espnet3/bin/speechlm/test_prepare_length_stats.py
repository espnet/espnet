"""Tests for `espnet3.bin.speechlm.prepare_length_stats`."""

import json
from unittest.mock import patch

import pytest
import yaml

from espnet3.bin.speechlm.prepare_length_stats import (
    get_parser,
    run,
    save_stats,
    worker,
)


def test_save_stats_writes_jsonl_and_rejects_empty(tmp_path):
    out = tmp_path / "stats_dialogue_demo.jsonl"
    save_stats({("dialogue", "demo", "u1"): 12, ("dialogue", "demo", "u2"): 24}, out)
    records = [
        json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()
    ]
    assert records == [{"u1": 12}, {"u2": 24}]

    with pytest.raises(ValueError, match="No examples found"):
        save_stats({}, tmp_path / "empty.jsonl")


def test_run_collects_stats_and_skips_existing_output(tmp_path):
    cfg = tmp_path / "train.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "job_type": "speechlm",
                "multimodal_io": {
                    "continuous_audio": {"attn_implementation": "flash_attention_3"}
                },
            }
        ),
        encoding="utf-8",
    )
    dataset_json = tmp_path / "train.json"
    dataset_json.write_text("{}", encoding="utf-8")

    captured_configs = []
    sentinel_preprocessor = object()

    class _FakeJobTemplate:
        def __init__(self, config, is_train, load_pretrained):
            assert is_train is True
            assert load_pretrained is False
            captured_configs.append(config)

        def build_preprocessor(self):
            return sentinel_preprocessor

    args = get_parser().parse_args(
        [
            "--train-config",
            str(cfg),
            "--output-dir",
            str(tmp_path / "stats"),
            "--train-unregistered-specifier",
            f"dialogue:demo:{dataset_json}",
            "--num-workers",
            "1",
            "--log-level",
            "WARNING",
        ]
    )

    with (
        patch.dict(
            "espnet3.bin.speechlm.prepare_length_stats._all_job_types",
            {"speechlm": _FakeJobTemplate},
        ),
        patch(
            "espnet3.bin.speechlm.prepare_length_stats.collect_length_stats",
            return_value={
                ("dialogue", "demo", "u1"): 32,
                ("dialogue", "demo", "u2"): 48,
            },
        ) as collect_mock,
    ):
        assert run(args) == 0
        # Second invocation reuses existing non-empty stats file.
        assert run(args) == 0

    assert collect_mock.call_count == 1
    assert collect_mock.call_args.args == (
        sentinel_preprocessor,
        1,
        "unregistered",
        f"dialogue:demo:{dataset_json}",
    )
    assert (
        captured_configs[0]["multimodal_io"]["continuous_audio"]["attn_implementation"]
        == "eager"
    )
    out = tmp_path / "stats" / "stats_dialogue_demo.jsonl"
    records = [
        json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()
    ]
    assert records == [{"u1": 32}, {"u2": 48}]


def test_worker_computes_lengths_from_dialogue_manifest(tmp_path):
    pytest.importorskip("sortedcontainers")
    dialogues = tmp_path / "dialogues.jsonl"
    dialogues.write_text(
        json.dumps(
            {
                "example_id": "u1",
                "messages": [["user", "text", "hello"], ["assistant", "text", "hi"]],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "train.json"
    manifest.write_text(
        json.dumps(
            {
                "data_entry": [
                    {
                        "name": "dialogue",
                        "path": str(dialogues),
                        "reader": "dialogue",
                    }
                ],
                "samples": ["u1"],
            }
        ),
        encoding="utf-8",
    )

    class _FakePreprocessor:
        def find_length(self, key, data_dict):
            return len(data_dict["dialogue"]) * 10

    stats = worker(
        _FakePreprocessor(),
        rank=0,
        world_size=1,
        unregistered_spec=f"dialogue:demo:{manifest}",
    )
    assert stats == {("dialogue", "demo", "u1"): 20}

    empty_shard = worker(
        _FakePreprocessor(),
        rank=1,
        world_size=2,
        unregistered_spec=f"dialogue:demo:{manifest}",
    )
    assert empty_shard == {}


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
