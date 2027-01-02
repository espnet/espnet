"""Atlas subcommands for ``espnet3``: ``init``, ``run``, ``status`` and ``stop``."""

from __future__ import annotations

import argparse
import logging
import shutil
import uuid
from collections import Counter
from importlib import resources
from pathlib import Path

from filelock import FileLock
from omegaconf import OmegaConf

from espnet3.bin.atlas.agents.cli import CliAgent
from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.config import load_atlas_config, load_study_config
from espnet3.bin.atlas.core.graph import load_graph
from espnet3.bin.atlas.core.scheduler import AtlasGraphRuntime
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.core.study_files import StudyDir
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


def _load_study(args):
    """Return ``(study_dir, config, state)`` of the study named by ``args``."""
    study_dir = Path(args.study_dir).resolve()
    return study_dir, load_study_config(study_dir), StateStore(study_dir)


def _load_runtime(study_dir: Path, recipe_dir: Path) -> AtlasGraphRuntime:
    """Rebuild the runtime of an initialized study with the configured agent."""
    config = load_study_config(study_dir)
    agent = _build_agent(config, recipe_dir)
    return AtlasGraphRuntime.load(study_dir, recipe_dir, agent=agent)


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
        entry.name[:-5]
        for entry in graphs_dir.iterdir()
        if entry.name.endswith(".yaml")
    )
    raise ValueError(
        f"atlas.application must name a packaged graph ({', '.join(names)}) "
        f"or a graph YAML file in the recipe, got {application!r}"
    )


def _initialize_study(recipe_dir, config_path, config, study_id, study_dir) -> int:
    """Initialize one study while holding its init lock."""
    files = StudyDir(study_dir)
    state = StateStore(study_dir)
    others = [
        study.study_id for study in state.list_studies() if study.study_id != study_id
    ]
    if files.config.is_file():
        existing = str(OmegaConf.load(files.config).atlas.study_name)
        if existing != study_id:
            others.append(existing)
    if others:
        raise AtlasError(
            f"{study_dir} already holds study {others[0]!r}; choose another "
            f"study_dir for {study_id!r}"
        )
    for directory in (files.knowledge_pack.parent, files.trials, files.node_runs):
        directory.mkdir(parents=True, exist_ok=True)

    graph_source = _find_graph_source(recipe_dir, str(config.atlas.application))
    # Validate before replacing the files an existing study reads.
    graph = load_graph(graph_source, recipe_dir=recipe_dir)
    pending = state.get_pending_node_runs(study_id)
    missing = sorted({row["node_name"] for row in pending} - set(graph.nodes))
    if missing:
        raise AtlasError("Graph is missing pending nodes: " + ", ".join(missing))

    save_yaml(files.config, config)
    write_text_atomically(files.graph, graph_source.read_text(encoding="utf-8"))
    state.create_or_load_study(study_id, study_dir)

    if not files.program.exists():
        objective = Path(str(config.atlas.objective_file))
        candidates = (config_path.parent / objective, recipe_dir / objective)
        source = next((path for path in candidates if path.is_file()), None)
        if source is not None:
            shutil.copyfile(source, files.program)
        else:
            files.program.write_text(
                "# Atlas Objective\n\nDescribe the search goal here.\n",
                encoding="utf-8",
            )

    if not state.list_node_runs(study_id):
        state.create_node_run(f"run_{uuid.uuid4().hex}", study_id, graph.start)
    return 0


def handle_run(args) -> int:
    """Run the study controller in-process, or submit it as a tick job."""
    study_dir = Path(args.study_dir).resolve()
    recipe_dir = Path(args.recipe_dir).resolve()
    _configure_logging()
    runtime = _load_runtime(study_dir, recipe_dir)
    return runtime.run(
        job_id=getattr(args, "job_id", None), poll_interval=args.poll_interval
    )


def handle_status(args) -> int:
    """Print the study's trials, best trial, stop file and recorded active jobs."""
    study_dir, config, state = _load_study(args)
    study_id = str(config.atlas.study_name)
    trials = state.list_trials(study_id)
    print(f"study_dir: {study_dir}")
    print(f"trials: {len(trials)}")
    if trials:
        metric = config.atlas.metric
        best = state.get_best_trial(study_id, str(metric.name), str(metric.mode))
        if best is not None:
            print(f"best: {best.trial_id} score={best.score}")
    counts = Counter(trial.status for trial in trials)
    if counts:
        summary = " ".join(
            f"{status}={count}" for status, count in sorted(counts.items())
        )
        print("trial_status: " + summary)
    stop_marker = StudyDir(study_dir).stop_marker
    print(f"stop_file: {'yes' if stop_marker.exists() else 'no'}")
    active = state.list_active_jobs(study_id)
    print(f"active_jobs: {len(active)}")
    for job in active:
        print(
            f"  {job.trial_id or '-'} {job.job_type} {job.status} id={job.external_id}"
        )
    return 0


def handle_stop(args) -> int:
    """Write the ``STOP`` file of an initialized study and mark it ``stopped``."""
    study_dir, config, state = _load_study(args)
    StudyDir(study_dir).stop_marker.write_text("stop\n", encoding="utf-8")
    state.update_study_status(str(config.atlas.study_name), "stopped")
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
