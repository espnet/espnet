"""egs2/TEMPLATE/asr1/pyscripts/utils/aggregate_eval.py (averages of VERSA results)."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).parents[3] / "egs2/TEMPLATE/asr1/pyscripts/utils/aggregate_eval.py"
)


@pytest.fixture(scope="module")
def aggregate_results():
    spec = importlib.util.spec_from_file_location("aggregate_eval", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.aggregate_results


def _aggregate(aggregate_results, tmp_path, lines):
    (tmp_path / "result.1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    aggregate_results(str(tmp_path), str(tmp_path), 1)
    return (tmp_path / "avg_result.txt").read_text(encoding="utf-8")


def test_versa_completion_records_are_not_averaged(aggregate_results, tmp_path):
    # VERSA v1.2.0 adds a record per row; its error text may hold a quote.
    record = {"schema": 1, "metrics": {"stoi": {"error": "No module named 'pystoi'"}}}
    rows = [
        {"key": "a", "_versa_completion": record, "pesq": 1.0, "sir": float("inf")},
        {"key": "b", "_versa_completion": record, "pesq": 3.0, "sir": float("inf")},
    ]

    averages = _aggregate(aggregate_results, tmp_path, [json.dumps(r) for r in rows])

    assert averages == "pesq: 2.0\nsir: inf\n"
    assert "_versa_completion" not in (tmp_path / "utt_result.txt").read_text()


def test_rows_of_old_versa_versions_are_still_read(aggregate_results, tmp_path):
    rows = [
        "{'key': 'a', 'pesq': 1.0, 'sir': inf}",
        "{'key': 'b', 'pesq': nan, 'sir': inf}",
    ]

    averages = _aggregate(aggregate_results, tmp_path, rows)

    assert averages == "pesq: 0.5\nsir: inf\n"


def test_word_error_rate_is_pooled_over_utterances(aggregate_results, tmp_path):
    counts = {"delete": 1, "insert": 0, "replace": 1, "equal": 8}
    row = {f"asr_{t}_{k}": v for t in ("wer", "cer") for k, v in counts.items()}
    rows = [{"key": "a", "ref_text": "don't", **row}, {"key": "b", **row}]

    averages = _aggregate(aggregate_results, tmp_path, [json.dumps(r) for r in rows])

    assert "asr_wer_equal: 16\n" in averages
    assert "asr_wer 0.2\n" in averages
