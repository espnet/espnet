"""``espnet3 leaderboard``: list requested models on the ESPnet leaderboard.

    HF_TOKEN=... espnet3 leaderboard update --dataset me/leaderboard_test --dry-run

``update`` runs the leaderboard job once: it reads the request table of the
leaderboard dataset, reads ``metrics.json`` from each requested model that
was not reviewed at its current commit, and writes the model's row to the
subtask table its system and test sets map to (``subtasks.yaml``). Nothing
is evaluated. The token comes from ``HF_TOKEN`` or the stored Hugging Face
login, never from the command line.
"""

from __future__ import annotations

import argparse
import logging
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def load_subtask_map(path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read a subtask map, by default the one shipped with this command.

    Args:
        path: A YAML list of ``{system, test_set, subtask_id}`` entries,
            each optionally with ``columns`` (score column renames);
            ``None`` reads ``subtasks.yaml`` next to this module.

    Returns:
        The entries.

    Raises:
        ValueError: An entry lacks one of the three keys, or its
            ``columns`` is not a mapping.

    Examples:
        >>> [e["subtask_id"] for e in load_subtask_map()
        ...  if e["system"] == "esp2_spk" and e["test_set"] == "vox1_o"]
        ['voxceleb_spk1']
    """
    if path is None:
        res = resources.files("espnet3.bin.leaderboard").joinpath("subtasks.yaml")
        text = res.read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    entries = yaml.safe_load(text) or []
    if not isinstance(entries, list):
        raise ValueError("a subtask map is a YAML list of entries")
    for e in entries:
        if not isinstance(e, dict):
            raise ValueError(f"subtask map entry {e!r} is not a mapping")
        missing = {"system", "test_set", "subtask_id"} - set(e or {})
        if missing:
            raise ValueError(f"subtask map entry {e} lacks {sorted(missing)}")
        if not isinstance(e.get("columns") or {}, dict):
            raise ValueError(f"columns of subtask map entry {e} must be a mapping")
    return [
        {
            **{k: str(e[k]) for k in ("system", "test_set", "subtask_id")},
            "columns": {str(k): str(v) for k, v in (e.get("columns") or {}).items()},
        }
        for e in entries
    ]


def _run_update(args) -> int:
    from espnet3.publication.leaderboard import process_requests

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("espnet3.publication.leaderboard").setLevel(logging.INFO)
    for name in ("httpx", "httpx2", "huggingface_hub"):  # one line per request
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        subtask_map = load_subtask_map(args.subtasks)
    except (OSError, ValueError, yaml.YAMLError) as e:
        print(f"espnet3 leaderboard: cannot read the subtask map: {e}")
        return 2
    report = process_requests(
        args.dataset,
        token=None,  # HF_TOKEN or the stored login, resolved by huggingface_hub
        dry_run=args.dry_run,
        subtask_map=subtask_map,
        model_ids=args.model or None,
    )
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
    return p
