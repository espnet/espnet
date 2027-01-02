"""Atlas subcommands for ``espnet3``: ``init``, ``run``, ``status`` and ``stop``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shutil
import sys
import time
import uuid
from importlib import resources
from pathlib import Path

from filelock import FileLock
from omegaconf import OmegaConf

from espnet3.bin.atlas.agents.cli import CliAgent
from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.config import load_atlas_config
from espnet3.bin.atlas.core.graph import Resources, load_graph
from espnet3.bin.atlas.core.scheduler import AtlasGraphRuntime
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.core.utils import save_yaml, write_text_atomically


def _configure_logging() -> None:
    """Raise the Atlas logger to ``INFO`` so a healthy controller is not silent."""
    if not logging.getLogger().handlers:
        logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("espnet3.bin.atlas").setLevel(logging.INFO)


def _build_agent(config, recipe_dir: Path):
    """Build the coding-agent client configured under ``config.atlas.agent``."""
    return CliAgent(config.atlas.agent, recipe_dir=recipe_dir)


def _resolve_study_dir(recipe_dir: Path, configured: str | Path) -> Path:
    """Resolve ``study_dir`` relative to the recipe root."""
    path = Path(configured)
    return path.resolve() if path.is_absolute() else (recipe_dir / path).resolve()


def _load_study_config(study_dir: Path):
    """Load a study's frozen ``atlas.yaml``, failing if the study is not initialized."""
    path = study_dir / "atlas.yaml"
    if not path.is_file():
        raise AtlasError(f"{study_dir} is not an Atlas study: {path} is missing")
    config = OmegaConf.load(path)
    OmegaConf.resolve(config)
    return config


def _load_runtime(study_dir: Path, recipe_dir: Path):
    """Rebuild the runtime from a study directory's saved config, graph and state."""
    config = _load_study_config(study_dir)
    return AtlasGraphRuntime(
        study_dir=study_dir,
        recipe_dir=recipe_dir,
        config=config,
        graph=load_graph(study_dir / "graph.yaml", recipe_dir=recipe_dir),
        state=StateStore(study_dir),
        trial_resources_default=Resources.from_config(
            getattr(config.atlas.submission, "resources", None)
        ),
        agent=_build_agent(config, recipe_dir),
    )


def handle_init(args) -> int:
    """Initialize a study: write its config, graph, objective and state."""
    recipe_dir = Path(args.recipe_dir).resolve()
    config_path = Path(args.config).resolve()
    config = load_atlas_config(config_path)
    study_id = str(config.atlas.study_name)
    study_dir = _resolve_study_dir(recipe_dir, config.atlas.study_dir)
    study_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(study_dir / ".init.lock"):
        return _initialize_study(recipe_dir, config_path, config, study_id, study_dir)


def _find_graph_source(recipe_dir: Path, application: str) -> Path:
    """Return the graph YAML named by ``application``: recipe file or packaged graph."""
    graphs_dir = resources.files("espnet3.bin.atlas").joinpath("graphs")
    if application and (recipe_dir / application).is_file():
        return (recipe_dir / application).resolve()
    packaged = graphs_dir.joinpath(f"{application}.yaml")
    if application and packaged.is_file():
        with resources.as_file(packaged) as path:
            return Path(path)
    names = sorted(
        p.name[:-5] for p in graphs_dir.iterdir() if p.name.endswith(".yaml")
    )
    raise ValueError(
        f"atlas.application must name a packaged graph ({', '.join(names)}) "
        f"or a graph YAML file in the recipe, got {application!r}"
    )


def _initialize_study(recipe_dir, config_path, config, study_id, study_dir) -> int:
    """Initialize one study while holding its init lock."""
    state = StateStore(study_dir)
    others = [s.study_id for s in state.list_studies() if s.study_id != study_id]
    if (study_dir / "atlas.yaml").is_file():
        existing = str(OmegaConf.load(study_dir / "atlas.yaml").atlas.study_name)
        if existing != study_id:
            others.append(existing)
    if others:
        raise AtlasError(
            f"{study_dir} already holds study {others[0]!r}; choose another "
            f"study_dir for {study_id!r}"
        )
    for name in ("knowledge", "trials", "node_runs"):
        (study_dir / name).mkdir(parents=True, exist_ok=True)

    application = str(getattr(config.atlas, "application", "") or "")
    graph_src = _find_graph_source(recipe_dir, application)
    # Validate before replacing the files an existing study reads.
    graph = load_graph(graph_src, recipe_dir=recipe_dir)
    pending = state.get_pending_node_runs(study_id)
    missing = sorted({row["node_name"] for row in pending} - set(graph.nodes))
    if missing:
        raise AtlasError("Graph is missing pending nodes: " + ", ".join(missing))

    save_yaml(study_dir / "atlas.yaml", config)
    write_text_atomically(
        study_dir / "graph.yaml", graph_src.read_text(encoding="utf-8")
    )
    state.create_or_load_study(study_id, study_dir)

    program_path = study_dir / "program.md"
    if not program_path.exists():
        objective = Path(str(getattr(config.atlas, "objective_file", "program.md")))
        sources = (config_path.parent / objective, recipe_dir / objective)
        source = next((p for p in sources if p.is_file()), None)
        if source is not None:
            shutil.copyfile(source, program_path)
        else:
            program_path.write_text(
                "# Atlas Objective\n\nDescribe the search goal here.\n",
                encoding="utf-8",
            )

    if not state.list_node_runs(study_id):
        runtime = _load_runtime(study_dir, recipe_dir)
        state.create_node_run(
            run_id=f"run_{uuid.uuid4().hex}",
            study_id=study_id,
            node_name=runtime.get_bootstrap_node_name(),
        )
    return 0


def _ensure_tick_job(
    runtime, resources: Resources, exclude_job_id: str | None = None
) -> str | None:
    """Keep exactly one controller tick job alive; return its job id (or ``None``)."""
    with FileLock(runtime.study_dir / ".lock_study_controller"):
        runtime.reconcile_tick_jobs(exclude_job_id=exclude_job_id)
        if (runtime.study_dir / "STOP").exists():
            runtime.logger.info("Study STOP file exists; no controller tick submitted.")
            return None
        active = [
            job
            for job in runtime.state.list_active_jobs(runtime.study_id)
            if job.job_type == "tick" and job.job_id != exclude_job_id
        ]
        if active:
            runtime.logger.info("Controller already active: %s", active[0].external_id)
            return active[0].job_id
        return _register_tick_job(runtime, resources)


def _register_tick_job(runtime, resources: Resources):
    """Submit the tick job (``atlas run --job-id <id>``) and record it."""
    study_dir, recipe_dir = runtime.study_dir, runtime.recipe_dir
    tick_dir = study_dir / "ticks" / f"tick_{uuid.uuid4().hex}"
    tick_dir.mkdir(parents=True, exist_ok=True)
    job_id = f"ar_tick_{uuid.uuid4().hex}"
    command = [
        sys.executable,
        "-m",
        "espnet3.bin.main",
        "atlas",
        "run",
        "--study-dir",
        str(study_dir),
        "--recipe-dir",
        str(recipe_dir),
        "--job-id",
        job_id,
    ]
    metadata = {
        "job_id": job_id,
        "command": command,
        "resources": resources.__dict__,
        "workdir": str(recipe_dir),
        "job_type": "tick",
    }
    repo_root = Path(__file__).resolve().parents[3]
    pythonpath = os.pathsep.join(
        p for p in (str(repo_root), os.environ.get("PYTHONPATH", "")) if p
    )
    try:
        job = runtime.submit_job(
            job_id=job_id,
            job_type="tick",
            name=f"ar-{study_dir.name.replace('_', '-')}-controller",
            command=command,
            workdir=recipe_dir,
            stdout=tick_dir / "stdout.log",
            stderr=tick_dir / "stderr.log",
            resources=resources,
            env={"PYTHONPATH": pythonpath},
            metadata=metadata,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        (tick_dir / "submission_error.txt").write_text(error + "\n", encoding="utf-8")
        runtime.state.append_event(
            runtime.study_id,
            "tick_job_submission_failed",
            {"job_id": job_id, "error": error},
        )
        raise
    tick_metadata = {**metadata, "backend": job.backend, "external_id": job.external_id}
    (tick_dir / "job.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create(tick_metadata)), encoding="utf-8"
    )
    return job_id


def handle_run(args) -> int:
    """Run the study controller in-process, or submit it as a tick job."""
    study_dir = Path(args.study_dir).resolve()
    recipe_dir = Path(args.recipe_dir).resolve()
    _configure_logging()
    config = _load_study_config(study_dir)
    state = StateStore(study_dir)
    runtime = _load_runtime(study_dir, recipe_dir)
    controller_cfg = getattr(config.atlas.submission, "controller", None)
    controller_resources = Resources.from_config(
        getattr(controller_cfg, "resources", None)
    )
    job_id = getattr(args, "job_id", None)
    if str(getattr(controller_cfg, "run_in", "local")) == "queue" and not job_id:
        _ensure_tick_job(runtime, controller_resources)
        return 0
    # Only a tick job hands over to a successor; a controller run by hand stays.
    handoff_after = (
        getattr(controller_cfg, "handoff_after_sec", 0) or None if job_id else None
    )
    status = "completed"
    try:
        asyncio.run(
            _run_controller_worker(
                runtime,
                job_id,
                controller_resources,
                handoff_after,
                time.monotonic(),
                args.poll_interval,
            )
        )
    except BaseException:
        status = "failed"
        raise
    finally:
        if job_id:
            state.update_job_status(job_id, status)
    return 0


async def _run_controller_worker(
    runtime, job_id, controller_resources, handoff_after, started, poll_interval=None
):
    """Tick, log and sleep until ``STOP``, study completion, or the handoff deadline."""

    def past_deadline() -> bool:
        return bool(handoff_after) and time.monotonic() - started >= handoff_after

    def hand_off() -> None:
        _ensure_tick_job(runtime, controller_resources, exclude_job_id=job_id)

    while True:
        if (runtime.study_dir / "STOP").exists():
            return
        if past_deadline():
            return hand_off()
        runtime.tick()
        runtime.logger.info(
            "tick done: study=%s running_trials=%d pending_node_runs=%d",
            runtime.study_id,
            len(runtime.state.list_trials(runtime.study_id, status="running")),
            len(runtime.state.get_pending_node_runs(runtime.study_id)),
        )
        if (runtime.study_dir / "STOP").exists():
            return
        if runtime.should_stop():
            active = [
                job
                for job in runtime.state.list_active_jobs(runtime.study_id)
                if job.job_id != job_id and job.job_type != "tick"
            ]
            if not runtime.state.get_pending_node_runs(runtime.study_id) and not active:
                return
        if past_deadline():
            return hand_off()
        active_trials = runtime.state.list_trials(runtime.study_id, status="running")
        key = (
            "tick_interval_sec_trial_active"
            if active_trials
            else "tick_interval_sec_idle"
        )
        interval = poll_interval or int(
            getattr(runtime.config.atlas, key, 600 if active_trials else 60) or 1
        )
        sleep_sec = float(max(1, interval))
        if handoff_after:
            remaining = handoff_after - (time.monotonic() - started)
            if remaining <= 0:
                return hand_off()
            sleep_sec = min(sleep_sec, remaining)
        await asyncio.sleep(sleep_sec)
        if past_deadline():
            return hand_off()


def handle_status(args) -> int:
    """Print the study's trials, best trial, stop file and recorded active jobs."""
    study_dir = Path(args.study_dir).resolve()
    config = _load_study_config(study_dir)
    state = StateStore(study_dir)
    study_id = str(config.atlas.study_name)
    trials = state.list_trials(study_id)
    print(f"study_dir: {study_dir}")
    print(f"trials: {len(trials)}")
    if trials:
        best = state.get_best_trial(
            study_id, str(config.atlas.metric.name), str(config.atlas.metric.mode)
        )
        if best is not None:
            print(f"best: {best.trial_id} score={best.score}")
    counts: dict[str, int] = {}
    for trial in trials:
        counts[trial.status] = counts.get(trial.status, 0) + 1
    if counts:
        print(
            "trial_status: " + " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        )
    print(f"stop_file: {'yes' if (study_dir / 'STOP').exists() else 'no'}")
    active = state.list_active_jobs(study_id)
    print(f"active_jobs: {len(active)}")
    for job in active:
        print(
            f"  {job.trial_id or '-'} {job.job_type} {job.status} id={job.external_id}"
        )
    return 0


def handle_stop(args) -> int:
    """Write the ``STOP`` file of an initialized study and mark it ``stopped``."""
    study_dir = Path(args.study_dir).resolve()
    config = _load_study_config(study_dir)
    (study_dir / "STOP").write_text("stop\n", encoding="utf-8")
    StateStore(study_dir).update_study_status(str(config.atlas.study_name), "stopped")
    return 0


def add_arguments(subparsers) -> None:
    """Register the ``atlas`` subcommand: ``init``, ``run``, ``status``, ``stop``."""
    parser = subparsers.add_parser(
        "atlas",
        help="Run and manage Atlas studies.",
        description="Run and manage ESPnet3 Atlas studies.",
    )
    commands = parser.add_subparsers(dest="atlas_command", required=True)
    init = commands.add_parser("init", help="Initialize a study from a recipe config.")
    init.add_argument("--recipe-dir", required=True)
    init.add_argument("--config", required=True)
    init.set_defaults(func=handle_init)
    run = commands.add_parser(
        "run", help="Run the study controller (in-process or as a tick job)."
    )
    run.add_argument("--study-dir", required=True)
    run.add_argument("--recipe-dir", required=True)
    run.add_argument("--poll-interval", type=float, default=None)
    run.add_argument("--job-id", default=None, help=argparse.SUPPRESS)
    run.set_defaults(func=handle_run)
    status = commands.add_parser("status", help="Show study status and best trial.")
    status.add_argument("--study-dir", required=True)
    status.set_defaults(func=handle_status)
    stop = commands.add_parser("stop", help="Stop a running study.")
    stop.add_argument("--study-dir", required=True)
    stop.set_defaults(func=handle_stop)
