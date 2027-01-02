"""Tests for the supervised command runner: timeouts and the early-stop poll."""

from __future__ import annotations

import subprocess

from espnet3.bin.atlas.core.scheduler import supervise


def _no_sleep(seconds):
    """Replace ``time.sleep`` in the supervisor."""


def test_run_supervised_kills_stubborn_child_and_ignores_late_early_stop(
    tmp_path, monkeypatch
):
    """A stuck child is killed on timeout; a finished child is not early-stopped."""
    killed, waited = [], []

    class Stubborn:
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            waited.append(timeout)
            if timeout is not None:
                raise subprocess.TimeoutExpired(cmd=["train"], timeout=timeout)
            return -9

        def kill(self):
            killed.append(True)

    def start_stubborn(*args, **kwargs):
        return Stubborn()

    monkeypatch.setattr(supervise.subprocess, "Popen", start_stubborn)
    monkeypatch.setattr(supervise.time, "sleep", _no_sleep)
    commands = [("train", tmp_path / "train.log", ["train"])]
    outcome = supervise.run_supervised(commands, tmp_path, timeout=0.0)
    assert outcome == ("timeout", "train", None)
    assert (killed, waited) == ([True], [30, None])

    class Finishing:
        done = False
        returncode = 0

        def poll(self):
            return 0 if self.done else None

        def terminate(self):
            raise AssertionError("should not terminate a finished process")

    finishing = Finishing()

    def start_finishing(*args, **kwargs):
        return finishing

    monkeypatch.setattr(supervise.subprocess, "Popen", start_finishing)

    def on_poll(is_running):
        finishing.done = True
        assert not is_running()
        return True

    outcome = supervise.run_supervised(commands, tmp_path, 60.0, on_poll)
    assert outcome == ("completed", "train", 0)
