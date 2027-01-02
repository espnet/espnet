"""Tests for the sharded VERSA metric of the SVS system."""

import io
import json
import pathlib
import subprocess

import pytest

from espnet3.systems.esp2_gan_svs.metrics.versa import ShardedVersaMetric

POPEN = "espnet3.systems.esp2_gan_svs.metrics.versa.subprocess.Popen"
SHARED_POPEN = "espnet3.components.metrics.versa.subprocess.Popen"


class FakeScorer:
    """Stands in for ``versa.bin.scorer``: one record per ``--pred`` line.

    Each record's ``mcd`` is the number at the end of its utterance id, so
    the averages tell which utterances were scored.
    """

    def __init__(self, fail_rank=None, failure_line=None):
        self.calls = []
        self.fail_rank = fail_rank
        self.failure_line = failure_line

    def __call__(self, cmd, stdout=None, stderr=None, env=None, **kwargs):
        self.calls.append(cmd)
        rank = int(cmd[cmd.index("--rank") + 1]) if "--rank" in cmd else 0
        pred = pathlib.Path(cmd[cmd.index("--pred") + 1])
        records = []
        for line in pred.read_text().splitlines():
            utt_id = line.split()[0]
            records.append({"key": utt_id, "mcd": float(utt_id[3:])})
        output_file = pathlib.Path(cmd[cmd.index("--output_file") + 1])
        output_file.write_text("".join(json.dumps(r) + "\n" for r in records))
        message = "scored\n"
        if self.failure_line is not None and rank == 1:
            message += self.failure_line + "\n"
        if stdout is not None and stdout is not subprocess.PIPE:
            stdout.write(message)
        return FakeProcess(1 if rank == self.fail_rank else 0, cmd, message)


class FakeProcess:
    def __init__(self, returncode, args, message):
        self.returncode = returncode
        self.args = args
        self.stdout = io.StringIO(message)

    def wait(self):
        return self.returncode


def _make_metric(nj):
    return ShardedVersaMetric(
        score_config=[{"name": "mcd_f0"}], outputs=["mcd"], use_gpu=False, nj=nj
    )


def _score(metric, tmp_path, count):
    wavs = [f"utt{i}" for i in range(1, count + 1)]
    wav_scp = tmp_path / "wav.scp"
    ref_scp = tmp_path / "ref.scp"
    wav_scp.write_text("".join(f"{u} {tmp_path}/{u}.wav\n" for u in wavs))
    ref_scp.write_text("".join(f"{u} {tmp_path}/ref_{u}.wav\n" for u in wavs))
    return metric({"wav": wav_scp, "ref": ref_scp}, "test", output_dir=tmp_path)


def test_nj_must_be_positive():
    with pytest.raises(ValueError, match="nj must be at least 1"):
        _make_metric(0)


def test_one_process_is_the_shared_metric(tmp_path, monkeypatch):
    scorer = FakeScorer()
    monkeypatch.setattr(SHARED_POPEN, scorer)
    assert _score(_make_metric(1), tmp_path, 4) == {"mcd": 2.5}
    (cmd,) = scorer.calls
    assert "--rank" not in cmd


def test_shards_score_every_utterance_once(tmp_path, monkeypatch):
    scorer = FakeScorer()
    monkeypatch.setattr(POPEN, scorer)
    assert _score(_make_metric(2), tmp_path, 5) == {"mcd": 3.0}

    eval_dir = tmp_path / "test" / "scoring" / "versa_eval"
    ranks = [cmd[cmd.index("--rank") + 1] for cmd in scorer.calls]
    assert ranks == ["0", "1", "2"]  # the warm-up first, then the shards
    shards = [(eval_dir / f"wav.{i}.scp").read_text().split() for i in range(3)]
    assert [line for line in shards[0] if line.startswith("utt")] == ["utt1"]
    assert [line for line in shards[1] if line.startswith("utt")] == ["utt2", "utt4"]
    assert [line for line in shards[2] if line.startswith("utt")] == ["utt3", "utt5"]
    joined = (eval_dir / "result.json").read_text().splitlines()
    assert sorted(json.loads(r)["key"] for r in joined) == [
        "utt1",
        "utt2",
        "utt3",
        "utt4",
        "utt5",
    ]
    assert (eval_dir / "versa.2.log").read_text() == "scored\n"


def test_more_processes_than_utterances(tmp_path, monkeypatch):
    scorer = FakeScorer()
    monkeypatch.setattr(POPEN, scorer)
    assert _score(_make_metric(8), tmp_path, 2) == {"mcd": 1.5}
    assert len(scorer.calls) == 2


def test_a_failed_shard_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(POPEN, FakeScorer(fail_rank=1))
    with pytest.raises(subprocess.CalledProcessError):
        _score(_make_metric(2), tmp_path, 5)


def test_a_metric_failure_in_a_shard_log_fails_the_run(tmp_path, monkeypatch):
    scorer = FakeScorer(failure_line="Error computing metric mcd_f0: boom")
    monkeypatch.setattr(POPEN, scorer)
    with pytest.raises(RuntimeError, match="Error computing metric mcd_f0"):
        _score(_make_metric(2), tmp_path, 5)
