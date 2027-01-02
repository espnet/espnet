"""Regression tests for BaseStage.execute's cache/run/write atomicity."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import StageContext, StageResult
from espnet3.bin.atlas.stages.base import BaseStage


def _context(tmp_path: Path, run_id: str = "run_1") -> StageContext:
    return StageContext(
        study_dir=tmp_path,
        recipe_dir=tmp_path,
        node_name="n",
        run_id=run_id,
        attempt_id="attempt_000000",
        graph=None,
        config=OmegaConf.create({}),
        state=None,
        agent=None,
        logger=logging.getLogger("test"),
        scheduler=None,
    )


class _CountingStage(BaseStage):
    def __init__(self, run_calls: list[int], delay: float = 0.0):
        self._run_calls = run_calls
        self._delay = delay

    def run(self, context) -> StageResult:
        if self._delay:
            time.sleep(self._delay)
        self._run_calls.append(1)
        return StageResult(status="success", message="ok")


def test_execute_caches_success_and_does_not_rerun(tmp_path):
    run_calls: list[int] = []
    stage = _CountingStage(run_calls)
    context = _context(tmp_path)

    first = stage.execute(context)
    second = stage.execute(context)

    assert first.status == "success" and second.status == "success"
    assert len(run_calls) == 1


def test_concurrent_execute_for_the_same_run_calls_run_once(tmp_path):
    """Two threads racing execute() for one run must not both call run().

    Before the fix, a stage with no ``study_lock_name`` had no lock at all
    around the cache check, so two concurrent ``execute()`` calls for the
    same run could both find no success marker and both call ``run()``.
    """
    run_calls: list[int] = []
    stage = _CountingStage(run_calls, delay=0.1)
    context = _context(tmp_path)

    results: list[StageResult] = []

    def call():
        results.append(stage.execute(context))

    t1 = threading.Thread(target=call)
    t2 = threading.Thread(target=call)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert len(run_calls) == 1
    assert all(r.status == "success" for r in results)


def test_forced_stage_execution_invalidates_stale_success_marker(tmp_path):
    """A forced re-run that fails must not leave a stale ``.stage_success.json``."""
    from omegaconf import OmegaConf

    from espnet3.bin.atlas.core.models import StageContext, StageResult
    from espnet3.bin.atlas.stages.base import BaseStage

    class _ToggleStage(BaseStage):
        def __init__(self, outcomes):
            self._outcomes = iter(outcomes)

        def run(self, context) -> StageResult:
            return StageResult(status=next(self._outcomes))

    stage = _ToggleStage(["success", "failure", "success"])
    study_dir = tmp_path / "study"
    study_dir.mkdir()

    def ctx(force):
        return StageContext(
            study_dir=study_dir,
            recipe_dir=tmp_path,
            node_name="n1",
            run_id="run_1",
            attempt_id="attempt_000000",
            graph=None,
            config=OmegaConf.create({"force": force}),
            state=None,
            agent=None,
            logger=None,
            scheduler=None,
        )

    assert stage.execute(ctx(False)).status == "success"
    assert stage.execute(ctx(True)).status == "failure"
    assert not (study_dir / "node_runs" / "run_1" / ".stage_success.json").exists()
    assert stage.execute(ctx(False)).status == "success"
