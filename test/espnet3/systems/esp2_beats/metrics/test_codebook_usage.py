"""Tests for the BEATs codebook usage metric."""

import math

import pytest
from omegaconf import OmegaConf

from espnet3.contract.metrics import (
    MetricContractError,
    check_metric_contract,
    check_metric_inputs,
    check_metric_output,
)
from espnet3.systems.base.metric import measure
from espnet3.systems.esp2_beats.metrics.codebook_usage import CodebookUsage

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                  | Description                   |
# |--------------------------------------------|-------------------------------|
# | test_codebook_usage_summarizes_targets     | Usage, entropy, perplexity.   |
# | test_uniform_codes_reach_codebook_size     | Uniform -> perplexity = K.    |
# | test_collapsed_codes_have_perplexity_one   | One code -> perplexity 1.     |
# | test_out_of_range_ids_raise                | id >= codebook_size raises.   |
# | test_empty_targets_raise                   | No ids raises.                |
# | test_invalid_codebook_size_raises          | codebook_size <= 0 raises.    |
# | test_declares_target_and_five_numbers      | Metric contract.              |
# | test_chunked_updates_match_one_update      | Counts accumulate globally.   |
# | test_reset_clears_the_counts               | A second test set starts over.|
# | test_states_merge_across_ranks             | state / merge / load.         |
# | test_update_checks_the_batch               | Non-text input is rejected.   |
# | test_measure_scores_target_scp             | Through the measure stage.    |


def _scp(tmp_path, text):
    path = tmp_path / "target.scp"
    path.write_text(text, encoding="utf-8")
    return {"target": path}


def test_codebook_usage_summarizes_targets(tmp_path):
    data = _scp(tmp_path, "0 3 3 1 2\n1 3 0\n")

    result = CodebookUsage(codebook_size=4)(data, "valid", tmp_path)

    assert result == {
        "num_tokens": 6,
        "used_codes": 4,
        "usage": 1.0,
        "entropy": 1.7925,
        "perplexity": 3.4641,
    }


def test_uniform_codes_reach_codebook_size(tmp_path):
    data = _scp(tmp_path, "0 0 1 2 3\n1 3 2 1 0\n")

    result = CodebookUsage(codebook_size=8)(data, "valid", tmp_path)

    assert result["usage"] == 0.5
    assert math.isclose(result["perplexity"], 4.0)


def test_collapsed_codes_have_perplexity_one(tmp_path):
    data = _scp(tmp_path, "0 5 5 5\n1 5\n")

    result = CodebookUsage(codebook_size=16)(data, "valid", tmp_path)

    assert result["used_codes"] == 1
    assert result["entropy"] == 0.0
    assert result["perplexity"] == 1.0


def test_out_of_range_ids_raise(tmp_path):
    data = _scp(tmp_path, "0 1 16\n")

    with pytest.raises(ValueError, match="codebook_size"):
        CodebookUsage(codebook_size=16)(data, "valid", tmp_path)


def test_empty_targets_raise(tmp_path):
    data = _scp(tmp_path, "0\n")

    with pytest.raises(ValueError, match="no target ids"):
        CodebookUsage(codebook_size=16)(data, "valid", tmp_path)


def test_invalid_codebook_size_raises():
    with pytest.raises(ValueError, match="positive"):
        CodebookUsage(codebook_size=0)


def test_declares_target_and_five_numbers():
    metric = CodebookUsage(codebook_size=4)

    check_metric_contract(metric)
    assert [(f.name, f.kind) for f in metric.inputs] == [("target", "text")]
    assert [f.name for f in metric.outputs] == [
        "num_tokens",
        "used_codes",
        "usage",
        "entropy",
        "perplexity",
    ]
    assert check_metric_inputs(metric, {"target": "target"}) == {"target": "target"}
    with pytest.raises(MetricContractError, match="unknown"):
        check_metric_inputs(metric, {"target": "target", "ref": "dataset:text"})
    metric.update(target=["0 1 2 3"])
    check_metric_output(metric, metric.compute())


def test_chunked_updates_match_one_update(tmp_path):
    """Entropy comes from the global counts, not from an average over chunks."""
    rows = ["0 0 0 0", "1 1", "2", "3 3 3", "0 1"]
    data = _scp(tmp_path, "".join(f"{i} {row}\n" for i, row in enumerate(rows)))
    whole = CodebookUsage(codebook_size=8)
    whole.update(target=rows)

    chunked = CodebookUsage(codebook_size=8)
    chunked.chunk_size = 2
    result = chunked(data, "valid", tmp_path)

    assert result == whole.compute()
    assert result["num_tokens"] == 12
    # Averaging the per-chunk entropies would give a different (lower) value.
    per_chunk = []
    for start in range(0, len(rows), 2):
        metric = CodebookUsage(codebook_size=8)
        metric.update(target=rows[start : start + 2])
        per_chunk.append(metric.compute()["entropy"])
    assert not math.isclose(sum(per_chunk) / len(per_chunk), result["entropy"])


def test_reset_clears_the_counts(tmp_path):
    metric = CodebookUsage(codebook_size=4)
    first = metric(_scp(tmp_path, "0 0 0 1\n"), "train", tmp_path)

    second = metric(_scp(tmp_path, "0 2 3\n"), "valid", tmp_path)

    assert first["num_tokens"] == 3
    assert second == CodebookUsage(codebook_size=4)(
        _scp(tmp_path, "0 2 3\n"), "valid", tmp_path
    )


def test_states_merge_across_ranks():
    ranks = [CodebookUsage(codebook_size=4) for _ in range(2)]
    ranks[0].update(target=["0 0 1"])
    ranks[1].update(target=["1 3", "3"])
    expected = CodebookUsage(codebook_size=4)
    expected.update(target=["0 0 1", "1 3", "3"])

    merged = CodebookUsage(codebook_size=4)
    merged.load_state(merged.merge_states([rank.state() for rank in ranks]))

    assert merged.compute() == expected.compute()
    # A merged state can keep receiving batches.
    merged.update(target=["2"])
    assert merged.code_counts == [2, 2, 1, 2]


def test_update_checks_the_batch():
    metric = CodebookUsage(codebook_size=4)

    with pytest.raises(MetricContractError, match="must be text"):
        metric.update(target=[[0, 1, 2]])
    with pytest.raises(ValueError):
        metric.update(target=["0 one 2"])


def test_measure_scores_target_scp(tmp_path):
    for name, text in (("train", "0 0 1\n1 2 3\n"), ("valid", "0 1 1\n")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "target.scp").write_text(text, encoding="utf-8")
    config = OmegaConf.create(
        {
            "inference_dir": str(tmp_path),
            "dataset": {"test": [{"name": "valid"}]},
            "metrics": [
                {
                    "metric": {
                        "_target_": "espnet3.systems.esp2_beats.metrics."
                        "codebook_usage.CodebookUsage",
                        "codebook_size": 4,
                    },
                    "inputs": {"target": "target"},
                }
            ],
        }
    )

    results = measure(config)

    (per_test,) = results.values()
    assert per_test == {
        "valid": {
            "num_tokens": 2,
            "used_codes": 1,
            "usage": 0.25,
            "entropy": 0.0,
            "perplexity": 1.0,
        }
    }
    assert (tmp_path / "metrics.json").is_file()
