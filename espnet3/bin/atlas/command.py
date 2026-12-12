"""Atlas subcommands for ``espnet3``."""

from __future__ import annotations

import logging
import shutil
import uuid
from importlib import resources
from pathlib import Path

from filelock import FileLock
from omegaconf import OmegaConf

from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.config import load_atlas_config
from espnet3.bin.atlas.core.graph import load_graph
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.core.utils import save_yaml, write_text_atomically


def _configure_logging() -> None:
    """Show ``info``-level Atlas logs on stderr.

    Without this only warnings reach the console, so a controller (login node
    or submitted tick job) looks silent while it is healthy. Only the Atlas
    logger is raised to ``INFO``; other libraries keep their own levels. A
    stderr handler is added only if the root logger has none (importing
    ``espnet3`` usually installs one already).
    """
    if not logging.getLogger().handlers:
        logging.basicConfig(
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    logging.getLogger("espnet3.bin.atlas").setLevel(logging.INFO)


def _resolve_study_dir(recipe_dir: Path, configured: str | Path) -> Path:
    """Resolve a study's configured ``study_dir`` relative to the recipe root."""
    path = Path(configured)
    return path.resolve() if path.is_absolute() else (recipe_dir / path).resolve()


def handle_init(args) -> int:
    """Initialize a study: write its config/graph/program and bootstrap its state.

    Implements ``espnet3 atlas init``. Loads ``args.config`` over the Atlas
    defaults (``resources/atlas_defaults.yaml``), creates
    ``config.atlas.study_dir`` with its ``knowledge``, ``trials`` and
    ``node_runs`` subdirectories, writes the resolved config to
    ``atlas.yaml``, copies the graph named by ``atlas.application`` to
    ``graph.yaml``, copies or creates ``program.md``, and registers the study
    and its first (bootstrap) node run in state. If a node run already exists
    for this study, the state is left as it is and only the written files are
    refreshed.

    Args:
        args: Parsed CLI args with ``recipe_dir`` and ``config`` (path to the
            recipe's ``atlas.yaml``).

    Returns:
        int: Always ``0``.

    Example:
        Running it for a config whose ``study_dir`` is ``exp/atlas/my_study``
        creates this tree (``program.md`` is the file named by
        ``atlas.objective_file``, or a short template if there is none)::

            <recipe_dir>/exp/atlas/my_study/
            |-- atlas.yaml            resolved study config (defaults merged in)
            |-- graph.yaml            copy of the graph named by atlas.application
            |-- program.md            the study's objective, edited by the user
            |-- state_studies.csv     the study record
            |-- state_node_runs.csv   one pending run of the first graph node
            |-- .state.lock           lock file for the state tables
            |-- knowledge/            knowledge pack, written by research_context
            |-- trials/               one directory per trial, filled as trials run
            `-- node_runs/            per-run artifacts of the graph nodes

        Trial records (``state_trials.csv``), job records (``state_jobs.csv``),
        ``state_events.csv`` and ``trials.csv`` appear once a study is run.

        >>> handle_init(argparse.Namespace(recipe_dir=".", config="conf/atlas.yaml"))
        0
    """
    recipe_dir = Path(args.recipe_dir).resolve()
    config_path = Path(args.config).resolve()
    config = load_atlas_config(config_path)
    study_id = str(config.atlas.study_name)

    # 1. The study directory and the subdirectories every study has.
    study_dir = _resolve_study_dir(recipe_dir, config.atlas.study_dir)
    study_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(study_dir / ".init.lock"):
        return _initialize_study(recipe_dir, config_path, config, study_id, study_dir)


def _initialize_study(recipe_dir, config_path, config, study_id, study_dir) -> int:
    """Initialize one study while serializing concurrent init commands."""
    for name in ("knowledge", "trials", "node_runs"):
        (study_dir / name).mkdir(parents=True, exist_ok=True)

    # 2. The graph: a graph YAML in the recipe, else a packaged graph by name.
    application = str(getattr(config.atlas, "application", "") or "")
    graphs_dir = resources.files("espnet3.bin.atlas").joinpath("graphs")
    packaged_graph = graphs_dir.joinpath(f"{application}.yaml")
    if application and (recipe_dir / application).is_file():
        graph_src = (recipe_dir / application).resolve()
    elif application and packaged_graph.is_file():
        with resources.as_file(packaged_graph) as path:
            graph_src = Path(path)
    else:
        names = (
            sorted(
                path.name[: -len(".yaml")]
                for path in graphs_dir.iterdir()
                if path.name.endswith(".yaml")
            )
            if graphs_dir.is_dir()
            else []
        )
        raise ValueError(
            f"atlas.application must name a packaged graph ({', '.join(names)}) "
            f"or a graph YAML file in the recipe, got {application!r}"
        )

    # Validate before replacing files read by an existing study.
    graph = load_graph(graph_src, recipe_dir=recipe_dir)
    state = StateStore(study_dir)
    pending = state.get_pending_node_runs(study_id)
    missing = sorted({row["node_name"] for row in pending} - set(graph.nodes))
    if missing:
        raise AtlasError("Graph is missing pending nodes: " + ", ".join(missing))

    # Freeze the study's config and graph for subsequent commands.
    save_yaml(study_dir / "atlas.yaml", config)
    write_text_atomically(
        study_dir / "graph.yaml", graph_src.read_text(encoding="utf-8")
    )
    state.create_or_load_study(study_id, study_dir)

    # 5. The objective (program.md), unless the study already has one: the file
    #    named by atlas.objective_file, next to the config or in the recipe,
    #    else a short template for the user to fill in.
    program_path = study_dir / "program.md"
    if not program_path.exists():
        objective_file = Path(
            str(getattr(config.atlas, "objective_file", "program.md"))
        )
        sources = (config_path.parent / objective_file, recipe_dir / objective_file)
        source = next((path for path in sources if path.is_file()), None)
        if source is not None:
            shutil.copyfile(source, program_path)
        else:
            program_path.write_text(
                "# Atlas Objective\n\nDescribe the search goal here.\n",
                encoding="utf-8",
            )

    # 6. Queue the first node run, once. Running init again on a study that
    #    already has node runs only refreshes the files above.
    if not state.list_node_runs(study_id):
        state.create_node_run(
            run_id=f"run_{uuid.uuid4().hex}",
            study_id=study_id,
            node_name=graph.start,
        )
    return 0


def handle_status(args) -> int:
    """Print a study's state: trials, best trial, controller activity, and jobs.

    Implements ``espnet3 atlas status``. The first three lines (``study_dir``,
    ``trials``, ``best``) are stable; the rest is a scheduler-independent summary
    read only from the study's recorded state and trial logs. It does not query
    the job scheduler, so a job's recorded status can lag behind reality.

    Args:
        args: Parsed CLI args with ``study_dir``.

    Returns:
        int: Always ``0``.

    Example:
        >>> handle_status(argparse.Namespace(study_dir="exp/atlas/my_study"))
        study_dir: exp/atlas/my_study
        trials: 3
        best: trial_002 score=0.12
        trial_status: running=2 accepted=1
        stop_file: no
        active_jobs: 2
          trial_000003 trial running id=3046983.pbs1
        0
    """
    study_dir = Path(args.study_dir).resolve()
    config = OmegaConf.load(study_dir / "atlas.yaml")
    state = StateStore(study_dir)
    study_id = str(config.atlas.study_name)
    trials = state.list_trials(study_id)
    print(f"study_dir: {study_dir}")
    print(f"trials: {len(trials)}")
    if trials:
        best = state.get_best_trial(
            study_id,
            metric=str(config.atlas.metric.name),
            mode=str(config.atlas.metric.mode),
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
    """Request a study stop and mark it ``stopped`` in state.

    Implements ``espnet3 atlas stop``. Writes a ``STOP`` sentinel file the
    running controller/worker loops check on each iteration, so the study
    winds down instead of being killed outright. Updating the study's status
    is best-effort: if ``atlas.yaml``/state cannot be read (for example the
    study was never initialized), the ``STOP`` file is still written and
    this still returns ``0``.

    Args:
        args: Parsed CLI args with ``study_dir``.

    Returns:
        int: Always ``0``.

    Example:
        >>> handle_stop(argparse.Namespace(study_dir="exp/atlas/my_study"))
        0
    """
    study_dir = Path(args.study_dir).resolve()
    (study_dir / "STOP").write_text("stop\n", encoding="utf-8")
    try:
        config = OmegaConf.load(study_dir / "atlas.yaml")
        StateStore(study_dir).update_study_status(
            str(config.atlas.study_name), "stopped"
        )
    except Exception:  # noqa: BLE001
        pass
    return 0


def add_arguments(subparsers) -> None:
    """Register the ``atlas`` subcommand (``init``/``status``/``stop``).

    Args:
        subparsers: The ``espnet3`` CLI's top-level subparsers action, as
            created by ``parser.add_subparsers()``.

    Returns:
        None.

    Example:
        >>> add_arguments(parser.add_subparsers())
    """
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
    status = commands.add_parser("status", help="Show study status and best trial.")
    status.add_argument("--study-dir", required=True)
    status.set_defaults(func=handle_status)
    stop = commands.add_parser("stop", help="Stop a running study.")
    stop.add_argument("--study-dir", required=True)
    stop.set_defaults(func=handle_stop)
