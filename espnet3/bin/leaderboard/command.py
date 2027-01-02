"""``espnet3 leaderboard``: list requested models on the ESPnet leaderboard.

    HF_TOKEN=... espnet3 leaderboard update --dataset me/leaderboard_test --dry-run
    espnet3 leaderboard backfill-params --dataset me/leaderboard_test --dry-run

``update`` runs the leaderboard job once: it reads the request table of the
leaderboard dataset, reads ``metrics.json`` from each requested model that
was not reviewed at its current commit, and writes the model's row to the
subtask table its task (from its system) and test sets map to
(``subtasks.yaml``). It also warns when a table disagrees with its
``sub_task_db`` entry (row order, columns, ``min``/``max``); these are to be
corrected by hand.

``backfill-params`` fills zero or missing parameter counts in existing rows
from public model metadata. It reports rows with no usable count.

Updating requires write access to the dataset; ``--dry-run``
only needs read access. The token comes from ``HF_TOKEN`` or the stored
Hugging Face login, never from the command line.
"""

from __future__ import annotations

import argparse
import logging
import sys
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import yaml

if TYPE_CHECKING:
    from espnet3.publication.leaderboard import SubtaskMap


def load_subtask_map(path: Optional[str] = None) -> "SubtaskMap":
    """Read a subtask map, by default the one shipped with this command.

    Args:
        path: A YAML file with ``tasks`` (``{system: task}``) and
            ``subtasks`` (``{task, test_set, subtask_id}`` entries, each
            optionally with ``columns``); ``None`` reads ``subtasks.yaml``
            next to this module.

    Returns:
        The :class:`espnet3.publication.leaderboard.SubtaskMap`.

    Raises:
        ValueError: See :meth:`SubtaskMap.from_dict`.

    Examples:
        >>> m = load_subtask_map()
        >>> m.tasks["esp2_spk"]
        'spk'
        >>> [e["subtask_id"] for e in m.subtasks
        ...  if e["task"] == "spk" and e["test_set"] == "vox1_o"]
        ['voxceleb_spk1']
    """
    from espnet3.publication.leaderboard import SubtaskMap

    if path is None:
        res = resources.files("espnet3.bin.leaderboard").joinpath("subtasks.yaml")
        text = res.read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    return SubtaskMap.from_dict(yaml.safe_load(text) or {})


def _run_update(args) -> int:
    from espnet3.publication.leaderboard import process_requests

    try:
        subtask_map = load_subtask_map(args.subtasks)
    except (OSError, ValueError, yaml.YAMLError) as e:
        print(f"espnet3 leaderboard: cannot read the subtask map: {e}")
        return 2
    return _run_job(
        args, process_requests, subtask_map=subtask_map, model_ids=args.model
    )


def _run_backfill_params(args) -> int:
    from espnet3.publication.leaderboard import backfill_parameters

    return _run_job(args, backfill_parameters, subtask_ids=args.subtask)


def _run_job(args, job, **kwargs) -> int:
    from espnet3.publication.leaderboard import DatasetAccessError

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("espnet3.publication.leaderboard").setLevel(logging.INFO)
    for name in ("httpx", "httpx2", "huggingface_hub"):  # one line per request
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        report = job(args.dataset, dry_run=args.dry_run, **kwargs)
    except DatasetAccessError as e:
        print(f"espnet3 leaderboard: {e}", file=sys.stderr)
        print(
            "Set HF_TOKEN or run `hf auth login` with a token that has "
            f"{e.action} access to this dataset.",
            file=sys.stderr,
        )
        if e.action == "write":
            print("Use --dry-run to preview changes with read access.", file=sys.stderr)
        return 1
    if not args.dry_run:
        print(f"written: {report.written or 'nothing'}")
    return 1 if report.errors else 0


def add_arguments(sub) -> argparse.ArgumentParser:
    """Add the ``leaderboard`` command group to the ``espnet3`` subparsers.

    Args:
        sub: The ``espnet3`` command's ``argparse`` subparsers object.

    Returns:
        The ``leaderboard`` parser.

    Examples:
        >>> parser = argparse.ArgumentParser(prog="espnet3")
        >>> _ = add_arguments(parser.add_subparsers(dest="command"))
        >>> parser.parse_args(["leaderboard", "update", "--dataset", "a/b"]).dry_run
        False
    """
    p = sub.add_parser(
        "leaderboard",
        help="list requested models on the ESPnet leaderboard",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    verbs = p.add_subparsers(dest="leaderboard_command", required=True)
    u = verbs.add_parser("update", help="review the requests once and write rows")
    u.add_argument("--dataset", required=True, help="leaderboard dataset repository")
    u.add_argument(
        "--dry-run", action="store_true", help="print the planned changes only"
    )
    u.add_argument(
        "--subtasks", help="subtask map YAML (default: the one shipped here)"
    )
    u.add_argument(
        "--model",
        action="append",
        help="process only the requests of this model (repeatable)",
    )
    u.set_defaults(func=_run_update)
    params = verbs.add_parser(
        "backfill-params",
        help="fill missing parameter counts from public model metadata",
    )
    params.add_argument(
        "--dataset", required=True, help="leaderboard dataset repository"
    )
    params.add_argument("--dry-run", action="store_true", help="print planned changes")
    params.add_argument(
        "--subtask",
        action="append",
        help="subtask ID to check (repeatable, default: all)",
    )
    params.set_defaults(func=_run_backfill_params)
    return p
