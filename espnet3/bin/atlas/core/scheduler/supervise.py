"""Run a trial's commands under a timeout and a periodic early-stop poll."""

from __future__ import annotations

import os
import subprocess
import time


def _terminate(process) -> None:
    """Terminate ``process``, killing it if it ignores the request."""
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_supervised(commands, cwd, timeout=None, on_poll=None, interval=0.0):
    """Run ``(group, log, argv)`` commands in order under a timeout and a poll hook.

    ``on_poll(is_running)`` is called every ``interval`` seconds; returning
    ``True`` stops the current command. Returns ``(outcome, group, returncode)``
    with outcome ``completed``, ``failure``, ``timeout`` or ``early_stopped``.
    """
    group = None
    for group, log_path, argv in commands:
        started = time.monotonic()
        next_check = started + interval
        with open(log_path, "a", encoding="utf-8") as log_handle:
            process = subprocess.Popen(
                argv,
                cwd=str(cwd),
                env=os.environ.copy(),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )

            def is_running() -> bool:
                return process.poll() is None

            while is_running():
                now = time.monotonic()
                if timeout is not None and now - started >= timeout:
                    _terminate(process)
                    return "timeout", group, None
                if on_poll is not None and now >= next_check:
                    if on_poll(is_running) and is_running():
                        _terminate(process)
                        return "early_stopped", group, None
                    next_check = time.monotonic() + interval
                if on_poll is None:
                    time.sleep(0.5)
                else:
                    time.sleep(min(5.0, max(0.1, next_check - time.monotonic())))
        if process.returncode != 0:
            return "failure", group, process.returncode
    return "completed", group, 0
