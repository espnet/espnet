"""Tests for espnet3.bin.atlas.stages.run_tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

from espnet3.bin.atlas.stages import run_tests as run_tests_mod
from espnet3.bin.atlas.stages.run_tests import RunTestsStage
from test.espnet3.bin.atlas._helpers import _context, _trial, load_yaml


def _fake_pytest(monkeypatch, returncode, stdout="out", stderr=""):
    """Replace subprocess.run in run_tests and record the calls."""
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    monkeypatch.setattr(run_tests_mod.subprocess, "run", fake_run)
    return calls


def _code_edit(**kwargs):
    return {"code_edit": kwargs}


def test_create_next_run_dir_numbers_runs_sequentially(tmp_path):
    first, n1 = run_tests_mod._create_next_run_dir(tmp_path)
    second, n2 = run_tests_mod._create_next_run_dir(tmp_path)
    assert (first.name, n1, second.name, n2) == ("run_001", 1, "run_002", 2)


def test_find_test_dirs_prefers_tests_subdir_then_test_files(tmp_path):
    (tmp_path / "a" / "tests").mkdir(parents=True)
    (tmp_path / "b" / "pkg").mkdir(parents=True)
    (tmp_path / "b" / "pkg" / "test_x.py").write_text("", encoding="utf-8")
    (tmp_path / "b" / "pkg" / "util.py").write_text("", encoding="utf-8")
    found = run_tests_mod._find_test_dirs(tmp_path, ["a", "b", "missing"])
    assert found == [tmp_path / "a" / "tests", tmp_path / "b" / "pkg" / "test_x.py"]


def test_find_test_dirs_falls_back_to_the_allowed_dirs(tmp_path):
    (tmp_path / "src").mkdir()
    found = run_tests_mod._find_test_dirs(tmp_path, ["src", "gone"])
    assert found == [tmp_path / "src", tmp_path / "gone"]


def test_run_tests_succeeds_and_logs_the_pytest_run(tmp_path, monkeypatch):
    calls = _fake_pytest(monkeypatch, 0, stdout="2 passed")
    context = _context(tmp_path, trial=_trial(), atlas=_code_edit(allowed_dirs=["src"]))
    (context.recipe_dir / "src" / "tests").mkdir(parents=True)

    result = RunTestsStage().run(context)

    assert result.status == "success"
    assert result.payload["run_index"] == 1
    assert Path(result.artifacts["pytest_log"]).read_text() == "2 passed"
    cmd, kwargs = calls[0]
    assert cmd[-1] == str(context.recipe_dir / "src" / "tests")
    assert kwargs["cwd"] == str(context.recipe_dir)
    run_dir = context.get_trial_dir() / "test_runs" / "run_001"
    meta = load_yaml(run_dir / "meta.yaml")
    assert meta["returncode"] == 0 and meta["trial_id"] == "trial_000001"
    assert not (run_dir / "error.log").exists()


def test_run_tests_failure_writes_error_log_including_stderr(tmp_path, monkeypatch):
    _fake_pytest(monkeypatch, 1, stdout="1 failed", stderr="boom")
    context = _context(tmp_path, trial=_trial(), atlas=_code_edit(allowed_dirs=["src"]))

    result = RunTestsStage().run(context)

    assert result.status == "failure"
    assert "run 1/5" in result.message
    error = Path(result.artifacts["error_log"]).read_text(encoding="utf-8")
    assert error == "1 failed\nboom"


def test_run_tests_gives_up_after_max_test_retries(tmp_path, monkeypatch):
    calls = _fake_pytest(monkeypatch, 1)
    context = _context(
        tmp_path,
        trial=_trial(),
        atlas=_code_edit(allowed_dirs=["src"], max_test_retries=2),
    )
    stage = RunTestsStage()

    statuses = [stage.run(context).status for _ in range(3)]

    assert statuses == ["failure", "failure", "max_retries_exceeded"]
    assert len(calls) == 2
    assert context.state.get_trial(context.current_trial.trial_id).status == "failed"


def test_run_tests_without_allowed_dirs_skips_pytest(tmp_path, monkeypatch):
    calls = _fake_pytest(monkeypatch, 1)
    context = _context(tmp_path, trial=_trial())

    result = RunTestsStage().run(context)

    assert result.status == "success"
    assert "No test files found" in result.message
    assert calls == []


def test_find_test_dirs_includes_nested_tests_subdirectories(tmp_path):
    """#28: Nested pkg/tests/test_model.py must not be dropped."""
    (tmp_path / "src" / "pkg" / "tests").mkdir(parents=True)
    smoke = tmp_path / "src" / "test_smoke.py"
    nested = tmp_path / "src" / "pkg" / "tests" / "test_model.py"
    smoke.write_text("", encoding="utf-8")
    nested.write_text("", encoding="utf-8")

    found = run_tests_mod._find_test_dirs(tmp_path, ["src"])

    assert found == sorted([smoke, nested])


def test_run_tests_bounds_timeout_and_returns_recoverable_failure(
    tmp_path, monkeypatch
):
    """#29: Hanging pytest raises TimeoutExpired and becomes a recoverable failure."""
    recorded = {}

    def fake_run(cmd, **kwargs):
        recorded["timeout"] = kwargs.get("timeout")
        raise subprocess.TimeoutExpired(
            cmd=cmd, timeout=kwargs["timeout"], output="partial", stderr=""
        )

    monkeypatch.setattr(run_tests_mod.subprocess, "run", fake_run)
    context = _context(
        tmp_path,
        trial=_trial(),
        atlas=_code_edit(allowed_dirs=["src"], test_timeout_sec=12),
    )

    result = RunTestsStage().run(context)

    assert recorded["timeout"] == 12.0
    assert result.status == "failure"
    error_text = Path(result.artifacts["error_log"]).read_text(encoding="utf-8")
    assert "timed out after 12s" in error_text
    assert "partial" in error_text


def test_retry_budget_counts_consecutive_failures(tmp_path, monkeypatch):
    """A successful test run resets the failure budget."""
    context = _context(
        tmp_path,
        trial=_trial(),
        atlas=_code_edit(allowed_dirs=["src"], max_test_retries=2),
    )
    stage = RunTestsStage()
    _fake_pytest(monkeypatch, 1)
    assert stage.run(context).status == "failure"
    _fake_pytest(monkeypatch, 0)
    assert stage.run(context).status == "success"
    _fake_pytest(monkeypatch, 1)
    assert stage.run(context).status == "failure"
    assert context.state.get_trial(context.current_trial.trial_id).status == "proposed"
