"""Tests for ``BaseStage.execute``: caching, locking and forced re-runs."""

from __future__ import annotations

import logging
import threading
import time

from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import StageContext, StageResult
from espnet3.bin.atlas.stages.base import BaseStage


def _context(tmp_path, force=False, run_id="run_1") -> StageContext:
    return StageContext(
        study_dir=tmp_path,
        recipe_dir=tmp_path,
        node_name="n",
        run_id=run_id,
        attempt_id="attempt_000000",
        graph=None,
        config=OmegaConf.create({"force": force}),
        state=None,
        agent=None,
        logger=logging.getLogger("test"),
        scheduler=None,
    )


class CountingStage(BaseStage):
    """Stage that records each ``run`` call, optionally after a delay."""

    def __init__(self, delay: float = 0.0):
        self.run_calls = 0
        self.delay = delay

    def run(self, context) -> StageResult:
        if self.delay:
            time.sleep(self.delay)
        self.run_calls += 1
        return StageResult(status="success", message="ok")


class ToggleStage(BaseStage):
    """Stage whose successive runs return the given statuses in order."""

    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)

    def run(self, context) -> StageResult:
        return StageResult(status=next(self.outcomes))


def test_execute_caches_success_and_does_not_rerun(tmp_path):
    stage = CountingStage()
    context = _context(tmp_path)
    first = stage.execute(context)
    second = stage.execute(context)
    assert first.status == "success" and second.status == "success"
    assert stage.run_calls == 1


def test_concurrent_execute_for_the_same_run_calls_run_once(tmp_path):
    """Two threads racing execute() for one run must not both call run()."""
    stage = CountingStage(delay=0.1)
    context = _context(tmp_path)
    results = []

    def call():
        results.append(stage.execute(context))

    threads = [threading.Thread(target=call) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert stage.run_calls == 1
    assert all(result.status == "success" for result in results)


def test_forced_stage_execution_invalidates_stale_success_marker(tmp_path):
    """A forced re-run that fails must not leave a stale ``.stage_success.json``."""
    stage = ToggleStage(["success", "failure", "success"])
    assert stage.execute(_context(tmp_path)).status == "success"
    assert stage.execute(_context(tmp_path, force=True)).status == "failure"
    marker_dir = tmp_path / "node_runs" / "run_1"
    assert not (marker_dir / ".stage_success.json").exists()
    assert (marker_dir / ".stage_failure.json").is_file()
    assert stage.execute(_context(tmp_path)).status == "success"
