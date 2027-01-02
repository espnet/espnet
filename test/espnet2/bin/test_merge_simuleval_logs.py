"""Tests for egs2/TEMPLATE/asr1/pyscripts/utils/merge_simuleval_logs.py."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "egs2/TEMPLATE/asr1/pyscripts/utils/merge_simuleval_logs.py"
)


def write_job(src, nj, job, predictions, n_source=None):
    """Write the split and the log of one job, as simuleval.sh leaves them."""
    n_source = len(predictions) if n_source is None else n_source
    split = src / f"split{nj}"
    out = src / f"out.{job}"
    split.mkdir(exist_ok=True)
    out.mkdir()
    (split / f"source.{job}").write_text("a.wav\n" * n_source, encoding="utf-8")
    with open(out / "instances.log", "w", encoding="utf-8") as f:
        for index, prediction in enumerate(predictions):
            f.write(json.dumps({"index": index, "prediction": prediction}) + "\n")


def run(src, nj):
    dst = src / "instances.log"
    command = [sys.executable, SCRIPT, "--src", src, "--nj", nj, "--dst", dst]
    result = subprocess.run(list(map(str, command)), capture_output=True, text=True)
    return result, dst


def test_merge_keeps_job_order_and_renumbers(tmp_path):
    nj = 11  # job 10 comes after job 9, not after job 1
    for job in range(1, nj + 1):
        write_job(tmp_path, nj, job, [f"{job}-ä", f"{job}-b"])
    result, dst = run(tmp_path, nj)
    assert result.returncode == 0, result.stderr
    merged = [json.loads(line) for line in dst.read_text("utf-8").splitlines()]
    assert [x["index"] for x in merged] == list(range(2 * nj))
    assert [x["prediction"] for x in merged] == [
        f"{job}-{s}" for job in range(1, nj + 1) for s in "äb"
    ]


@pytest.mark.parametrize("n_finished", [0, 1])
def test_unfinished_job_is_an_error(tmp_path, n_finished):
    write_job(tmp_path, 2, 1, ["a", "b"])
    write_job(tmp_path, 2, 2, ["c"] * n_finished, n_source=2)
    result, dst = run(tmp_path, 2)
    assert result.returncode != 0
    assert f"job 2: {n_finished} of 2 sentences" in result.stderr
    assert not dst.exists()
