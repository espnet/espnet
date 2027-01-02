"""Turn a published model's ``metrics.json`` into an ESPnet leaderboard row.

The ESPnet leaderboard (the Hugging Face Space ``espnet/TheESPnetLeaderBoard``)
shows one table per subtask; subtasks belong to fixed tasks (``spk``, ...).
A row holds ``model_id``, ``system``, ``params`` (whole millions, as text),
``url`` and one column per score, named ``<test set>:<metric>``. The scores
are read from the ``metrics.json`` that the ``measure`` stage writes and
``pack_model`` copies into the bundle::

    {"<metric class path>": {"<test set>": {"<metric>": <number>, ...}}}

Nothing here evaluates a model. The conversion functions only read files a
model repository already has and need no network access. The job,
:func:`process_requests`, reads the leaderboard's request table, fetches each
requested model's files and writes the rows; :class:`HubStore` and
:class:`HubModelFetcher` are its only parts that talk to the Hub.
"""

from __future__ import annotations

import fnmatch
import io
import json
import logging
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)

logger = logging.getLogger(__name__)

HF_URL = "https://huggingface.co/"

# "- Total parameters: `28,532,866`" in the model card pack_model writes
# (espnet3/utils/publication_utils.py).
_TOTAL_PARAMS = re.compile(r"Total parameters:\s*`?([\d,]+)`?")

# Which way is better for the metrics `sub_task_db` uses, to catch a typo there.
_BETTER = {
    **dict.fromkeys(("wer", "cer", "ter", "eer", "mindcf"), "min"),
    **dict.fromkeys(("mcd", "log_f0_rmse"), "min"),
    **dict.fromkeys(("bleu", "utmos"), "max"),
}


class LeaderboardError(ValueError):
    """A model cannot be listed; the message says why, for its request."""


class RoutingError(LeaderboardError):
    """The subtask map or a subtask table has no place for a model's scores.

    The model itself is fine: its request stays unreviewed, and a later run
    lists it once the map or the table covers it.
    """


class DatasetAccessError(PermissionError):
    """The configured credentials cannot access a leaderboard dataset table."""

    def __init__(self, action: str, message: str):
        """Store the failed action and its dataset-specific message."""
        super().__init__(message)
        self.action = action


def read_metrics(text: Optional[str]) -> Dict[str, Any]:
    """Parse the text of a ``metrics.json`` file.

    Args:
        text: The file's text, or ``None`` when the repository has no
            ``metrics.json``.

    Returns:
        The parsed mapping ``{metric: {test set: {name: value}}}``.

    Raises:
        LeaderboardError: The file is missing, empty, not JSON, or not a
            JSON object.

    Examples:
        >>> read_metrics('{"m.EER": {"vox1_o": {"EER": 0.755}}}')
        {'m.EER': {'vox1_o': {'EER': 0.755}}}
        >>> read_metrics(None)
        Traceback (most recent call last):
        espnet3.publication.leaderboard.LeaderboardError: no metrics.json ...
    """
    if text is None:
        raise LeaderboardError(
            "no metrics.json in the model repository; run the measure stage "
            "before pack_model"
        )
    if not text.strip():
        raise LeaderboardError("metrics.json is empty")
    try:
        metrics = json.loads(text)
    except json.JSONDecodeError as e:
        raise LeaderboardError(f"metrics.json is not valid JSON: {e}") from e
    if not isinstance(metrics, dict):
        raise LeaderboardError("metrics.json must hold a JSON object")
    return metrics


def list_test_sets(metrics: Mapping[str, Any]) -> List[str]:
    """Return the test-set names of ``metrics``, in first-seen order.

    Args:
        metrics: Parsed ``metrics.json`` (see :func:`read_metrics`).

    Returns:
        The test-set names.

    Examples:
        >>> list_test_sets({"a.EER": {"vox1_o": {}, "vox1_e": {}},
        ...                 "a.MinDCF": {"vox1_o": {}}})
        ['vox1_o', 'vox1_e']
    """
    names: List[str] = []
    for per_test in metrics.values():
        if isinstance(per_test, Mapping):
            names.extend(t for t in per_test if t not in names)
    return names


def read_num_params(
    meta: Optional[Mapping[str, Any]], readme: Optional[str]
) -> Optional[int]:
    """Return the model's parameter count, or ``None`` when it is unknown.

    ``num_params`` in ``meta.yaml`` comes first; otherwise the "Total
    parameters" line of the model card.

    Args:
        meta: Parsed ``meta.yaml``, or ``None``.
        readme: Text of the model card ``README.md``, or ``None``.

    Returns:
        The number of parameters, or ``None``.

    Examples:
        >>> read_num_params({"num_params": 1200}, None)
        1200
        >>> read_num_params({}, "- Total parameters: `28,532,866`")
        28532866
        >>> read_num_params(None, "no count here") is None
        True
    """
    value = (meta or {}).get("num_params")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    match = _TOTAL_PARAMS.search(readme or "")
    if match:
        return int(match.group(1).replace(",", "")) or None
    return None


def _check_name(kind: str, name: Any) -> str:
    if not isinstance(name, str) or not name:
        raise LeaderboardError(f"{kind} name {name!r} in metrics.json is not a name")
    if ":" in name:
        # The Space splits a column name at its first ':'.
        raise LeaderboardError(f"{kind} name {name!r} in metrics.json contains ':'")
    return name


def _check_number(column: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LeaderboardError(f"{column} in metrics.json is {value!r}, not a number")
    if not math.isfinite(value):
        raise LeaderboardError(f"{column} in metrics.json is {value}, not finite")
    return float(value)


def metrics_to_row(
    model_id: str,
    metrics: Mapping[str, Any],
    meta: Optional[Mapping[str, Any]] = None,
    readme: Optional[str] = None,
    test_sets: Optional[Iterable[str]] = None,
    *,
    hub_num_params: Optional[int] = None,
) -> Dict[str, Any]:
    """Build the leaderboard row of a model from its ``metrics.json``.

    Every number of every listed test set becomes a column
    ``<test set>:<metric>``. ``system`` is the ESPnet3 system that produced
    the model (``meta.yaml``), so that models of different systems in one
    subtask table can be told apart; ``""`` when unknown. ``params`` is the
    parameter count in whole millions, as text (``""`` when unknown), which
    is what the Space's "Parameters (M)" column parses with ``int()``.

    Args:
        model_id: Hugging Face repository id, ``namespace/name``.
        metrics: Parsed ``metrics.json`` (see :func:`read_metrics`).
        meta: Parsed ``meta.yaml`` of the bundle, or ``None``.
        readme: Text of the model card, used when ``meta`` has no
            ``num_params``.
        test_sets: Test sets to include; ``None`` includes all of them.
        hub_num_params: Hub SafeTensors count if no count is published in the bundle.

    Returns:
        ``{"model_id", "system", "params", "url",
        "<test set>:<metric>": float, ...}``, with the score columns sorted
        by name.

    Raises:
        LeaderboardError: ``metrics`` has no score for the selected test
            sets, a score is not a finite number, a name contains ``:``, or
            two metric classes report the same column.

    Examples:
        >>> row = metrics_to_row(
        ...     "espnet/model",
        ...     {"x.EER": {"vox1_o": {"EER": 0.755}},
        ...      "x.MinDCF": {"vox1_o": {"minDCF": 0.06078}}},
        ...     meta={"num_params": 28532866})
        >>> row["params"], row["vox1_o:EER"], row["vox1_o:minDCF"]
        ('29', 0.755, 0.06078)
    """
    if not isinstance(model_id, str) or model_id.count("/") != 1:
        raise LeaderboardError(f"model id {model_id!r} is not namespace/name")
    wanted = None if test_sets is None else set(test_sets)
    scores: Dict[str, float] = {}
    for metric_class, per_test in metrics.items():
        if not isinstance(per_test, Mapping):
            raise LeaderboardError(
                f"{metric_class} in metrics.json maps to {per_test!r}, "
                "not to test sets"
            )
        for test_set, values in per_test.items():
            _check_name("test set", test_set)
            if wanted is not None and test_set not in wanted:
                continue
            if not isinstance(values, Mapping):
                raise LeaderboardError(
                    f"{metric_class} / {test_set} in metrics.json is "
                    f"{values!r}, not a mapping of scores"
                )
            for name, value in values.items():
                column = f"{test_set}:{_check_name('metric', name)}"
                if column in scores:
                    raise LeaderboardError(
                        f"{column} is reported by more than one metric in "
                        "metrics.json"
                    )
                scores[column] = _check_number(column, value)
    if not scores:
        which = "" if wanted is None else f" for test sets {sorted(wanted)}"
        raise LeaderboardError(f"metrics.json has no scores{which}")

    num_params = read_num_params(meta, readme) or hub_num_params
    params = "" if num_params is None else str(round(num_params / 1e6))
    row: Dict[str, Any] = {
        "model_id": model_id,
        "system": str((meta or {}).get("system") or ""),
        "params": params,
        "url": HF_URL + model_id,
    }
    row.update(sorted(scores.items()))
    return row


# --------------------------------------------------------------------------- #
# Model to subtask
# --------------------------------------------------------------------------- #
@dataclass
class SubtaskMap:
    """Which leaderboard subtask table a model's scores go into.

    Tasks and subtasks are the leaderboard's own, fixed categories. A system
    is assigned to a task, and several systems may share one (two TTS
    systems both go to the TTS task). Within a task, a test set names the
    subtask. The system the model came from is kept in the row's ``system``
    column instead of choosing the table.

    Attributes:
        tasks: ``{system: task_id}``, ``task_id`` as in ``sub_task_db``.
        subtasks: Entries ``{"task", "test_set", "subtask_id"}``, each with
            optional ``"columns"`` renames (see :func:`rename_columns`).

    Examples:
        >>> m = SubtaskMap.from_dict({
        ...     "tasks": {"esp2_spk": "spk"},
        ...     "subtasks": [{"task": "spk", "test_set": "vox1_o",
        ...                   "subtask_id": "voxceleb_spk1"}]})
        >>> m.tasks, m.subtasks[0]["subtask_id"]
        ({'esp2_spk': 'spk'}, 'voxceleb_spk1')
    """

    tasks: Dict[str, str]
    subtasks: List[Dict[str, Any]]

    @classmethod
    def from_dict(cls, data: Any) -> "SubtaskMap":
        """Validate and build a map from its YAML form.

        Args:
            data: ``{"tasks": {system: task}, "subtasks": [entry, ...]}``.

        Returns:
            The map.

        Raises:
            ValueError: The layout is wrong, an entry lacks a key, its
                ``columns`` is not a mapping, a subtask's task has no
                system assigned to it, there is no task or no subtask, a
                test set of a task is listed twice, or a subtask renames two
                scores to one column.
        """
        if not isinstance(data, Mapping):
            raise ValueError("a subtask map is a mapping with tasks and subtasks")
        tasks = data.get("tasks") or {}
        entries = data.get("subtasks") or []
        if not isinstance(tasks, Mapping):
            raise ValueError("tasks of a subtask map must map a system to a task")
        if not isinstance(entries, list):
            raise ValueError("subtasks of a subtask map must be a list")
        if not tasks or not entries:
            raise ValueError("a subtask map needs at least one task and one subtask")
        subtasks = []
        seen = set()
        renamed: Dict[Tuple[str, str], str] = {}
        for e in entries:
            if not isinstance(e, Mapping):
                raise ValueError(f"subtask map entry {e!r} is not a mapping")
            missing = {"task", "test_set", "subtask_id"} - set(e)
            if missing:
                raise ValueError(f"subtask map entry {e} lacks {sorted(missing)}")
            if not isinstance(e.get("columns") or {}, Mapping):
                raise ValueError(f"columns of subtask map entry {e} must be a mapping")
            if str(e["task"]) not in {str(t) for t in tasks.values()}:
                raise ValueError(
                    f"subtask {e['subtask_id']} is in task {e['task']!r}, "
                    "which no system is assigned to"
                )
            key = (str(e["task"]), str(e["test_set"]))
            if key in seen:
                raise ValueError(
                    f"test set {key[1]!r} of task {key[0]!r} is listed twice in "
                    "the subtask map"
                )
            seen.add(key)
            for score, column in (e.get("columns") or {}).items():
                target = (str(e["subtask_id"]), str(column))
                if renamed.setdefault(target, str(score)) != str(score):
                    raise ValueError(
                        f"subtask {target[0]} renames both {renamed[target]!r} and "
                        f"{str(score)!r} to {target[1]!r}"
                    )
            subtasks.append(
                {
                    **{k: str(e[k]) for k in ("task", "test_set", "subtask_id")},
                    "columns": {
                        str(k): str(v) for k, v in (e.get("columns") or {}).items()
                    },
                }
            )
        return cls({str(k): str(v) for k, v in tasks.items()}, subtasks)


def find_subtasks(
    system: Optional[str],
    test_sets: Iterable[str],
    subtask_map: SubtaskMap,
) -> Dict[str, List[str]]:
    """Group a model's test sets by the leaderboard subtask they belong to.

    Args:
        system: ``system`` from the model's ``meta.yaml``.
        test_sets: Test-set names from its ``metrics.json``.
        subtask_map: The :class:`SubtaskMap`.

    Returns:
        ``{subtask_id: [test set, ...]}``.

    Raises:
        LeaderboardError: ``system`` is empty.
        RoutingError: ``system`` is assigned to no task, or no test set has a
            subtask in its task.

    Examples:
        >>> m = SubtaskMap({"esp2_spk": "spk"}, [{"task": "spk",
        ...     "test_set": "vox1_o", "subtask_id": "voxceleb_spk1"}])
        >>> find_subtasks("esp2_spk", ["vox1_o", "vox1_e"], m)
        {'voxceleb_spk1': ['vox1_o']}
    """
    if not system:
        raise LeaderboardError(
            "meta.yaml names no system, so the model cannot be matched to a "
            "leaderboard subtask"
        )
    task = subtask_map.tasks.get(system)
    if task is None:
        raise RoutingError(f"system {system!r} is not assigned to a leaderboard task")
    lookup = {
        e["test_set"]: e["subtask_id"]
        for e in subtask_map.subtasks
        if e["task"] == task
    }
    found: Dict[str, List[str]] = {}
    test_sets = list(test_sets)
    for test_set in test_sets:
        subtask_id = lookup.get(test_set)
        if subtask_id is not None:
            found.setdefault(subtask_id, []).append(test_set)
    if not found:
        raise RoutingError(
            f"no leaderboard subtask of task {task!r} for test sets {test_sets}"
        )
    return found


# --------------------------------------------------------------------------- #
# The job: plan
# --------------------------------------------------------------------------- #
@dataclass
class ModelFiles:
    """The files of one model repository at one commit.

    Attributes:
        sha: Commit hash the files were read at.
        meta: Parsed ``meta.yaml``, or ``None``.
        metrics_text: Text of ``metrics.json``, or ``None`` when absent.
        readme: Text of ``README.md``, or ``None``.
        hub_num_params: Parameter count reported by Hugging Face for SafeTensors.
    """

    sha: str
    meta: Optional[Dict[str, Any]] = None
    metrics_text: Optional[str] = None
    readme: Optional[str] = None
    hub_num_params: Optional[int] = None


class ModelUnavailable(LeaderboardError):
    """The requested repository does not exist or cannot be read."""


@dataclass
class Table:
    """The rows of one dataset config and the type of each column.

    Attributes:
        rows: One dict per row, in table order.
        types: ``{column: "string" | "int64" | "float64" | "bool" | ...}``,
            in column order.
    """

    rows: List[Dict[str, Any]]
    types: Dict[str, str]


@dataclass
class JobReport:
    """What a run of :func:`process_requests` did, or would do.

    Attributes:
        changes: One line per planned change.
        errors: One line per model left for the next run.
        unrouted: One line per model the subtask map or a subtask table does
            not cover yet; its requests are left as they are.
        warnings: One line per problem :func:`check_tables` found in the
            dataset; the job does not correct them.
        written: Configs written to the dataset (empty in a dry run).
    """

    changes: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    unrouted: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    written: List[str] = field(default_factory=list)


def _cast(value: Any, dtype: str) -> Any:
    if value is None:
        return None
    if dtype in ("string", "large_string"):
        return str(value)
    if dtype.startswith("int"):
        return None if value == "" else int(value)
    if dtype.startswith("float") or dtype == "double":
        return None if value == "" else float(value)
    if dtype == "bool":
        return bool(value)
    return value


def _needs_params(row: Mapping[str, Any]) -> bool:
    return row.get("url") is not False and row.get("params") in (None, "", 0, "0")


_ROW_FIELDS = ("model_id", "system", "params", "url")


def rename_columns(
    row: Mapping[str, Any],
    subtask_id: str,
    subtask_map: SubtaskMap,
) -> Dict[str, Any]:
    """Rename a row's score columns to the names a subtask table uses.

    A subtask-map entry may carry ``columns: {<test set>:<metric>: name}``
    for a table whose columns are named otherwise (for example ``eer``
    instead of ``vox1_o:EER``).

    Args:
        row: A row from :func:`metrics_to_row`.
        subtask_id: The subtask the row goes to.
        subtask_map: The :class:`SubtaskMap`.

    Returns:
        The row with its columns renamed.

    Raises:
        RoutingError: A renamed score would overwrite another column.

    Examples:
        >>> m = SubtaskMap({"esp2_spk": "spk"}, [{"task": "spk",
        ...     "test_set": "vox1_o", "subtask_id": "voxceleb_spk1",
        ...     "columns": {"vox1_o:EER": "eer"}}])
        >>> rename_columns({"model_id": "a/b", "vox1_o:EER": 0.7},
        ...                "voxceleb_spk1", m)
        {'model_id': 'a/b', 'eer': 0.7}
    """
    names: Dict[str, str] = {}
    for e in subtask_map.subtasks:
        if e["subtask_id"] == subtask_id:
            names.update(e.get("columns") or {})
    renamed: Dict[str, Any] = {}
    for k, v in row.items():
        column = names.get(k, k)
        if column in renamed:
            raise RoutingError(
                f"the subtask map gives {subtask_id} two values for column {column!r}"
            )
        renamed[column] = v
    return renamed


def parse_sort_metric(metrics: Optional[Iterable[str]]) -> Optional[Tuple[str, bool]]:
    """Return the column a subtask table is ranked by, from ``sub_task_db``.

    The ``metrics`` field of a subtask lists ``<test set>:<metric>:min|max``
    (``<test set>`` may be empty); the first entry ranks the table.

    Args:
        metrics: The subtask's ``metrics`` list, or ``None``.

    Returns:
        ``(column, descending)``, or ``None`` when there is no usable entry.

    Examples:
        >>> parse_sort_metric([":eer:min", ":mindcf:max"])
        ('eer', False)
        >>> parse_sort_metric(["test:bleu:max"])
        ('test:bleu', True)
    """
    for entry in metrics or []:
        parts = str(entry).split(":")
        if len(parts) == 3 and parts[1] and parts[2] in ("min", "max"):
            column = f"{parts[0]}:{parts[1]}" if parts[0] else parts[1]
            return column, parts[2] == "max"
        return None
    return None


def sort_rows(rows: List[Dict[str, Any]], column: str, descending: bool):
    """Sort table rows by ``column``; rows without a value go last.

    The sort is stable, so rows with equal values keep their order.

    Args:
        rows: Table rows.
        column: Column to rank by.
        descending: Higher is better.

    Returns:
        The sorted rows.

    Examples:
        >>> [r["eer"] for r in sort_rows(
        ...     [{"eer": 1.8}, {"eer": None}, {"eer": 0.7}], "eer", False)]
        [0.7, 1.8, None]
    """
    with_value = [r for r in rows if r.get(column) is not None]
    without = [r for r in rows if r.get(column) is None]
    with_value.sort(key=lambda r: r[column], reverse=descending)
    return with_value + without


def check_tables(
    subtasks: Iterable[Mapping[str, Any]], read_table: Callable[[str], Table]
) -> List[str]:
    """Find subtask tables that disagree with their ``sub_task_db`` entry.

    Three mistakes are reported: a known metric with the wrong ``min`` or
    ``max``, a metric the table has no column for, and rows that are not in
    the order of the ranking metric.

    Args:
        subtasks: The rows of ``sub_task_db``.
        read_table: Returns the :class:`Table` of a config and raises
            ``LookupError`` when there is none; such a subtask is skipped.

    Returns:
        One line per problem.

    Examples:
        >>> table = Table([{"cer": 8.1}], {"cer": "double"})
        >>> check_tables([{"sub_task_id": "tts", "metrics": [":wer:max"]}],
        ...              lambda config: table)  # doctest: +NORMALIZE_WHITESPACE
        ['sub_task_db: tts has wer:max, but a lower wer is better',
         'tts_db: no column wer, which sub_task_db lists']
    """
    problems = []
    for subtask in subtasks:
        config = f"{subtask['sub_task_id']}_db"
        metrics = subtask.get("metrics")
        try:
            table = read_table(config)
        except LookupError:
            table = None
        for entry in metrics or []:
            parsed = parse_sort_metric([entry])
            if parsed is None:
                continue
            column, descending = parsed
            name, direction = column.split(":")[-1], "max" if descending else "min"
            better = _BETTER.get(name.lower(), direction)
            if better != direction:
                problems.append(
                    f"sub_task_db: {subtask['sub_task_id']} has {name}:{direction}, "
                    f"but a {'lower' if better == 'min' else 'higher'} {name} is better"
                )
            if table is not None and column not in table.types:
                problems.append(
                    f"{config}: no column {column}, which sub_task_db lists"
                )
        ranking = parse_sort_metric(metrics)
        if table is None or ranking is None or ranking[0] not in table.types:
            continue
        if sort_rows(table.rows, *ranking) != table.rows:
            problems.append(f"{config}: rows are not in the order of {ranking[0]}")
    return problems


def fit_row(row: Mapping[str, Any], table: Table) -> Tuple[Dict[str, Any], List[str]]:
    """Fit a leaderboard row to the columns of an existing table.

    The table's columns decide: a score the table has no column for is
    left out (and returned), a column the row has no value for is empty.

    Args:
        row: A row from :func:`metrics_to_row`.
        table: The subtask table the row goes into.

    Returns:
        The fitted row and the names of the scores left out.

    Raises:
        RoutingError: The row has none of the table's score columns.

    Examples:
        >>> table = Table([], {"model_id": "string", "params": "string",
        ...                    "url": "string", "vox1_o:EER": "float64"})
        >>> row, left_out = fit_row({"model_id": "a/b", "params": "29",
        ...     "url": "u", "vox1_o:EER": 0.755, "vox1_o:actDCF": 0.1}, table)
        >>> row["vox1_o:EER"], left_out
        (0.755, ['vox1_o:actDCF'])
    """
    scores = [c for c in row if c not in _ROW_FIELDS]
    if not any(c in table.types for c in scores):
        raise RoutingError(
            f"the subtask table has none of the columns {scores}; its score "
            f"columns are {[c for c in table.types if c not in _ROW_FIELDS]}"
        )
    fitted = {c: _cast(row.get(c), t) for c, t in table.types.items()}
    return fitted, [c for c in scores if c not in table.types]


# ``commit_version`` of a request the job rejected because the model's
# repository could not be read. It is not a commit, so the repository is
# looked up again on every run and the request is reprocessed once it exists;
# it is not empty, so the rejection is not mistaken for a hand review.
UNAVAILABLE = "unavailable"


def _is_job_managed(request: Mapping[str, Any]) -> bool:
    # A request reviewed without a commit was reviewed by hand; leave it.
    return not request.get("reviewed") or bool(request.get("commit_version"))


def _needs_review(requests: List[Mapping[str, Any]], sha: str) -> bool:
    return any(
        not r.get("reviewed") or r.get("commit_version") != sha for r in requests
    )


def _mark(status: Dict[str, Dict[str, Any]], model_id, sha, now, ok: bool) -> None:
    status[model_id] = {
        "reviewed": True,
        "date_review": now,
        "commit_version": sha,
        "valid_repo": ok,
        "need_review": not ok,
    }


def plan_updates(
    requests: Table,
    fetch: Callable[[str], ModelFiles],
    load_table: Callable[[str], Table],
    subtask_map: SubtaskMap,
    now: str,
    report: JobReport,
    model_ids: Optional[Iterable[str]] = None,
    rankings: Optional[Mapping[str, Tuple[str, bool]]] = None,
) -> Tuple[Dict[str, Table], Dict[str, Dict[str, Any]]]:
    """Decide the rows to write and the requests to mark, without writing.

    A model is (re)processed when one of its requests is not reviewed or was
    reviewed at another commit than the repository's current one. A model
    that can be listed gets its row replaced or added in every subtask its
    test sets map to, and its requests are marked ``valid_repo=True``,
    ``need_review=False``. A model that cannot be listed (no repository, no
    usable ``metrics.json``, no system) has its requests marked
    ``valid_repo=False``, ``need_review=True``; its rows already in a table
    are kept. A model the subtask map or a subtask table does not cover keeps
    its requests as they are, so it is listed once they do. Any other failure
    (network, a missing subtask table) leaves the model's requests as they are, to
    be retried by the next run.
    A request marked reviewed without a ``commit_version`` was reviewed by
    hand and is left alone.

    Args:
        requests: The ``request_db`` table.
        fetch: Returns the :class:`ModelFiles` of a model id at its current
            commit; raises :class:`ModelUnavailable` for a missing repository.
        load_table: Returns the :class:`Table` of a dataset config.
        subtask_map: See :func:`find_subtasks`.
        now: Review time, written to ``date_review``.
        report: Receives one line per change, unrouted model and error.
        model_ids: Process only these models; ``None`` processes all.
        rankings: ``{config: (column, descending)}``; a changed table is
            sorted by its column, as the Space ranks rows by their order.

    Returns:
        The changed subtask tables, by config name, and the new request
        fields, by model id.
    """
    only = None if model_ids is None else set(model_ids)
    rankings = rankings or {}
    tables: Dict[str, Table] = {}
    changed: Dict[str, Table] = {}
    status: Dict[str, Dict[str, Any]] = {}
    ranked: List[Tuple[int, str, str]] = []  # (line in report.changes, config, model)

    by_model: Dict[str, List[Mapping[str, Any]]] = {}
    for r in requests.rows:
        by_model.setdefault(r["model_id"], []).append(r)

    for model_id, rows in by_model.items():
        if only is not None and model_id not in only:
            continue
        rows = [r for r in rows if _is_job_managed(r)]
        if not rows:
            continue
        try:
            files = fetch(model_id)
        except ModelUnavailable as e:
            if all(r.get("reviewed") and not r.get("valid_repo") for r in rows):
                continue  # already rejected for this
            _mark(status, model_id, UNAVAILABLE, now, ok=False)
            report.changes.append(f"{model_id}: reject: {e}")
            continue
        except Exception as e:  # noqa: BLE001 - one model must not stop the run
            report.errors.append(f"{model_id}: {type(e).__name__}: {e}")
            continue
        if not _needs_review(rows, files.sha):
            continue
        at = f"{model_id} @ {files.sha[:9]}"
        try:
            metrics = read_metrics(files.metrics_text)
            system = (files.meta or {}).get("system")
            targets = find_subtasks(system, list_test_sets(metrics), subtask_map)
            new_rows = {
                f"{sid}_db": rename_columns(
                    metrics_to_row(
                        model_id,
                        metrics,
                        files.meta,
                        files.readme,
                        test_sets,
                        hub_num_params=files.hub_num_params,
                    ),
                    sid,
                    subtask_map,
                )
                for sid, test_sets in targets.items()
            }
            for config in new_rows:
                if config not in tables:
                    tables[config] = load_table(config)
            fitted = {c: fit_row(r, tables[c]) for c, r in new_rows.items()}
        except DatasetAccessError:
            raise
        except RoutingError as e:
            report.unrouted.append(f"{at}: {e}")
            continue
        except LeaderboardError as e:
            _mark(status, model_id, files.sha, now, ok=False)
            report.changes.append(f"{at}: reject: {e}")
            continue
        except Exception as e:  # noqa: BLE001
            report.errors.append(f"{at}: {type(e).__name__}: {e}")
            continue

        for config, (row, left_out) in fitted.items():
            table = changed.get(config) or tables[config]
            kept = [r for r in table.rows if r.get("model_id") != model_id]
            verb = "replace" if len(kept) < len(table.rows) else "add"
            if verb == "replace" and [row] == [
                r for r in table.rows if r.get("model_id") == model_id
            ]:
                verb = "keep"
            else:
                changed[config] = Table(kept + [row], table.types)
            scores = ", ".join(
                f"{k}={v}" for k, v in row.items() if k not in _ROW_FIELDS
            )
            line = f"{at}: {verb} row in {config} ({scores})"
            if config in rankings:
                ranked.append((len(report.changes), config, model_id))
            if left_out:
                line += f"; no column for {left_out}"
            if "system" not in tables[config].types:
                line += "; the table has no system column"
            report.changes.append(line)
        _mark(status, model_id, files.sha, now, ok=True)
        report.changes.append(f"{at}: mark request reviewed")

    for config, table in changed.items():
        if config in rankings:
            table.rows = sort_rows(table.rows, *rankings[config])
    # A later model can move an earlier one, so ranks come from the final tables.
    for index, config, model_id in ranked:
        rank = [r.get("model_id") for r in (changed.get(config) or tables[config]).rows]
        report.changes[index] += f"; rank {rank.index(model_id) + 1} of {len(rank)}"
    return changed, status


def apply_request_status(
    requests: Table, status: Mapping[str, Mapping[str, Any]]
) -> Optional[Table]:
    """Return ``requests`` with the new fields of ``status`` applied.

    Only requests the job manages are changed: a request reviewed by hand
    (reviewed, with no ``commit_version``) keeps its decision, even when the
    same model has another request the job did review, and even when the
    hand review happened while the job was running.

    Args:
        requests: The ``request_db`` table, as read just before writing.
        status: New field values by model id, from :func:`plan_updates`.

    Returns:
        The updated table, or ``None`` when nothing changes.
    """
    rows, touched = [], False
    for r in requests.rows:
        new = dict(r)
        if not _is_job_managed(r):
            rows.append(new)
            continue
        for k, v in status.get(r["model_id"], {}).items():
            if k in requests.types:
                new[k] = _cast(v, requests.types[k])
        touched |= new != r
        rows.append(new)
    return Table(rows, requests.types) if touched else None


# --------------------------------------------------------------------------- #
# The job: Hugging Face Hub
# --------------------------------------------------------------------------- #
def train_files(
    config: str, files: Iterable[str], card: Mapping[str, Any]
) -> List[str]:
    """Return the parquet files of the ``train`` split of ``config``.

    The paths the dataset card declares for the config's ``train`` split are
    used when there are any. Otherwise only ``<config>/train-*.parquet``,
    the names ``push_to_hub`` writes, is: a broader ``<config>/*.parquet``
    would also pick up another split's files, and writing the table back
    would publish them as ``train``.

    Args:
        config: Config name.
        files: Every file in the dataset repository.
        card: The dataset card's metadata, with its ``configs`` list.

    Returns:
        The matching parquet files, sorted.

    Examples:
        >>> train_files("vox", ["vox/train-0.parquet", "vox/test-0.parquet"], {})
        ['vox/train-0.parquet']
    """
    patterns: List[str] = []
    for entry in card.get("configs") or []:
        if entry.get("config_name") != config:
            continue
        data_files = entry.get("data_files") or []
        if isinstance(data_files, (str, dict)):
            data_files = [data_files]
        for d in data_files:
            if isinstance(d, str):  # a bare path is the train split
                patterns.append(d)
            elif d.get("split", "train") == "train":
                paths = d.get("path") or []
                patterns.extend([paths] if isinstance(paths, str) else paths)
    if not patterns:
        patterns = [f"{config}/train-*.parquet"]
    return sorted(
        f
        for f in files
        if f.endswith(".parquet") and any(fnmatch.fnmatch(f, p) for p in patterns)
    )


class HubStore:
    """Read and write the tables of the leaderboard dataset.

    Tables are read from their parquet files rather than with
    ``datasets.load_dataset``, which refuses a table with no rows. They are
    written with ``Dataset.push_to_hub(config_name=...)``, as the Space does
    for ``request_db``, which replaces the config's files and its
    ``dataset_info`` in the dataset card.
    """

    def __init__(self, repo_id: str, token: Optional[str] = None):
        """Open the dataset ``repo_id``.

        Args:
            repo_id: The dataset repository.
            token: Hugging Face token; ``None`` uses the logged-in one.
        """
        from huggingface_hub import HfApi

        self.repo_id = repo_id
        self._token = token
        self._api = HfApi(token=token)

    @contextmanager
    def _dataset_access(self, action: str, config: str) -> Iterator[None]:
        from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

        target = f"Cannot {action} {config!r} in Hugging Face dataset {self.repo_id!r}"
        try:
            yield
        except LocalTokenNotFoundError as e:
            raise DatasetAccessError(action, f"{target} (no token found).") from e
        except HfHubHTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status not in (401, 403):
                raise
            raise DatasetAccessError(action, f"{target} (HTTP {status}).") from e

    def _config_files(self, config: str, revision: str) -> List[str]:
        info = self._api.dataset_info(self.repo_id, revision=revision)
        card = info.card_data.to_dict() if info.card_data else {}
        return train_files(config, [s.rfilename for s in info.siblings or []], card)

    def read_table(self, config: str) -> Table:
        """Read the ``train`` split of ``config`` at the latest commit.

        Args:
            config: Config name, such as ``request_db`` or ``vox1_o_db``.

        Returns:
            The :class:`Table`.

        Raises:
            LookupError: The dataset has no such config.
        """
        import pyarrow as pa

        _, shards = self._read_shards(config)
        parts = list(shards.values())
        arrow = pa.concat_tables(parts) if len(parts) > 1 else parts[0]
        types = {f.name: str(f.type) for f in arrow.schema}
        return Table(arrow.to_pylist(), types)

    def _read_shards(self, config: str):
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        with self._dataset_access("read", config):
            revision = self._api.dataset_info(self.repo_id).sha
            files = self._config_files(config, revision)
            if not files:
                raise LookupError(f"{self.repo_id} has no config {config!r}")
            return revision, {
                path: pq.read_table(
                    hf_hub_download(
                        self.repo_id,
                        path,
                        repo_type="dataset",
                        revision=revision,
                        token=self._token,
                    )
                )
                for path in files
            }

    def write_parameter_counts(self, config: str, values: Mapping[str, int]) -> bool:
        """Fill missing counts in the latest shards, guarding the dataset revision."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        from huggingface_hub import CommitOperationAdd

        revision, shards = self._read_shards(config)
        operations = []
        for path, table in shards.items():
            index = table.schema.get_field_index("params")
            if index < 0 or "model_id" not in table.column_names:
                continue
            fields = ["model_id", "params"]
            if "url" in table.column_names:
                fields.append("url")
            dtype = table.schema.field(index)
            rows = table.select(fields).to_pylist()
            counts = [
                (
                    _cast(values[row["model_id"]], str(dtype.type))
                    if _needs_params(row) and row["model_id"] in values
                    else row["params"]
                )
                for row in rows
            ]
            if counts == table["params"].to_pylist():
                continue
            updated = table.set_column(index, dtype, pa.array(counts, type=dtype.type))
            buffer = io.BytesIO()
            pq.write_table(updated, buffer)
            operations.append(CommitOperationAdd(path, buffer.getvalue()))
        if operations and not self._commit_shards(
            config,
            revision,
            operations,
            f"leaderboard: fill parameters in {config}",
        ):
            raise LeaderboardError(
                f"dataset {self.repo_id!r} changed while updating {config!r}; "
                "rerun backfill-params"
            )
        return bool(operations)

    def _commit_shards(self, config, revision, operations, message) -> bool:
        """Commit on top of ``revision``; ``False`` if the dataset has moved on."""
        from huggingface_hub.errors import HfHubHTTPError

        with self._dataset_access("write", config):
            try:
                self._api.create_commit(
                    self.repo_id,
                    operations=operations,
                    commit_message=message,
                    repo_type="dataset",
                    parent_commit=revision,
                )
            except HfHubHTTPError as e:
                if e.response is None or e.response.status_code != 412:
                    raise
                return False
        return True

    def update_table(
        self,
        config: str,
        update: Callable[[Table], Optional[Table]],
        message: str,
        attempts: int = 5,
    ) -> bool:
        """Edit rows of ``config`` without losing another writer's changes.

        The commit is accepted only on the revision the rows were read at.
        When the dataset changed in between, the rows are read again and
        ``update`` is applied to them. ``update`` must keep the number of
        rows, because the dataset card records it.

        Args:
            config: Config name.
            update: Returns the new :class:`Table` of the one it is given, or
                ``None`` to leave it as it is. Called once per parquet file.
            message: Commit message.
            attempts: How often to try before giving up.

        Returns:
            Whether anything was written.

        Raises:
            LeaderboardError: The dataset changed during every attempt.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq
        from huggingface_hub import CommitOperationAdd

        for _ in range(attempts):
            revision, shards = self._read_shards(config)
            operations = []
            for path, shard in shards.items():
                types = {f.name: str(f.type) for f in shard.schema}
                new = update(Table(shard.to_pylist(), types))
                if new is None:
                    continue
                buffer = io.BytesIO()
                pq.write_table(
                    pa.Table.from_pylist(new.rows, schema=shard.schema), buffer
                )
                operations.append(CommitOperationAdd(path, buffer.getvalue()))
            if not operations:
                return False
            if self._commit_shards(config, revision, operations, message):
                return True
            logger.info("%s changed while updating %s; retrying", self.repo_id, config)
        raise LeaderboardError(
            f"dataset {self.repo_id!r} changed during all {attempts} attempts to "
            f"update {config!r}; run the job again"
        )

    def write_table(self, config: str, table: Table, message: str) -> None:
        """Replace the rows of ``config`` with ``table.rows``.

        Args:
            config: Config name.
            table: The complete new table; its column types are kept.
            message: Commit message.
        """
        from datasets import Dataset, Features, Value

        features = Features({c: Value(t) for c, t in table.types.items()})
        columns = {c: [r.get(c) for r in table.rows] for c in table.types}
        with self._dataset_access("write", config):
            Dataset.from_dict(columns, features=features).push_to_hub(
                self.repo_id,
                config_name=config,
                split="train",
                token=self._token,
                commit_message=message,
            )


class HubModelFetcher:
    """Fetch a model's ``meta.yaml``, ``metrics.json`` and ``README.md``.

    All three are read at the repository's current commit, which is what
    ``commit_version`` records.
    """

    def __init__(self, token: Optional[Union[str, bool]] = None):
        """Set the token.

        Args:
            token: Hugging Face token; ``None`` uses the logged-in one and
                ``False`` makes public reads without authentication.
        """
        from huggingface_hub import HfApi

        self._token = token
        self._api = HfApi(token=token)

    def __call__(self, model_id: str) -> ModelFiles:
        """Return the :class:`ModelFiles` of ``model_id``.

        Raises:
            ModelUnavailable: The repository does not exist or is private.
        """
        return self._fetch(model_id, include_metrics=True)

    def read_parameters(self, model_id: str) -> Optional[int]:
        """Read the published count without fetching evaluation results or weights."""
        files = self._fetch(model_id, include_metrics=False)
        return read_num_params(files.meta, files.readme) or files.hub_num_params

    def _fetch(self, model_id: str, *, include_metrics: bool) -> ModelFiles:
        import yaml
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import (
            EntryNotFoundError,
            GatedRepoError,
            RepositoryNotFoundError,
        )

        try:
            info = self._api.model_info(model_id)
        except (RepositoryNotFoundError, GatedRepoError) as e:
            raise ModelUnavailable(
                f"model repository {model_id} does not exist or is not public"
            ) from e
        if getattr(info, "private", False):
            raise ModelUnavailable(f"model repository {model_id} is not public")
        sha = info.sha

        def read(name: str) -> Optional[str]:
            try:
                path = hf_hub_download(model_id, name, revision=sha, token=self._token)
            except EntryNotFoundError:
                return None
            with open(path, encoding="utf-8") as f:
                return f.read()

        meta_text = read("meta.yaml")
        try:
            meta = yaml.safe_load(meta_text) if meta_text else None
        except yaml.YAMLError:
            meta = None
        hub_total = (getattr(info, "safetensors", None) or {}).get("total")
        return ModelFiles(
            sha=sha,
            meta=meta if isinstance(meta, dict) else None,
            metrics_text=read("metrics.json") if include_metrics else None,
            readme=read("README.md"),
            hub_num_params=(
                hub_total if type(hub_total) is int and hub_total > 0 else None
            ),
        )


def backfill_parameters(
    dataset_repo: str,
    dry_run: bool = False,
    subtask_ids: Optional[Iterable[str]] = None,
    *,
    store: Any = None,
    read_parameters: Optional[Callable[[str], Optional[int]]] = None,
) -> JobReport:
    """Fill zero or missing counts in existing rows from public model repositories.

    Args:
        dataset_repo: Leaderboard dataset repository.
        dry_run: Report planned changes without writing them.
        subtask_ids: Subtasks to inspect; defaults to those in ``sub_task_db``.
        store: Optional dataset store for tests.
        read_parameters: Optional model metadata reader for tests.

    Returns:
        The job report.
    """
    store = store if store is not None else HubStore(dataset_repo)
    if read_parameters is None:
        read_parameters = HubModelFetcher(token=False).read_parameters
    if subtask_ids is None:
        subtask_ids = (r["sub_task_id"] for r in store.read_table("sub_task_db").rows)

    report = JobReport()
    cache: Dict[str, Optional[int]] = {}
    for subtask_id in dict.fromkeys(subtask_ids):
        config = f"{subtask_id}_db"
        try:
            table = store.read_table(config)
        except LookupError as e:
            report.errors.append(str(e))
            continue
        if "params" not in table.types or "model_id" not in table.types:
            continue
        values = {}
        for model_id in dict.fromkeys(
            row["model_id"] for row in table.rows if _needs_params(row)
        ):
            if not isinstance(model_id, str) or model_id.count("/") != 1:
                continue
            if model_id not in cache:
                try:
                    cache[model_id] = read_parameters(model_id)
                except ModelUnavailable:
                    cache[model_id] = None
                except (
                    Exception
                ) as e:  # noqa: BLE001 - other models can still be filled
                    cache[model_id] = None
                    report.errors.append(f"{model_id}: {type(e).__name__}: {e}")
            raw_count = cache[model_id]
            count = round(raw_count / 1e6) if raw_count is not None else 0
            if count > 0:
                values[model_id] = count
                report.changes.append(f"{config}: {model_id}: {count}M parameters")
            else:
                report.changes.append(f"{config}: {model_id}: no whole-million count")
        if values and not dry_run and store.write_parameter_counts(config, values):
            report.written.append(config)
    for line in report.changes or ["nothing to do"]:
        if dry_run:
            print(f"[dry run] {line}")
        else:
            logger.info(line)
    for line in report.errors:
        logger.warning("left for the next run: %s", line)
    return report


def process_requests(
    dataset_repo: str,
    token: Optional[str] = None,
    dry_run: bool = False,
    subtask_map: Optional[SubtaskMap] = None,
    *,
    model_ids: Optional[Iterable[str]] = None,
    store: Any = None,
    fetch: Optional[Callable[[str], ModelFiles]] = None,
    now: Optional[str] = None,
) -> JobReport:
    """Run the leaderboard job once: review requests and write rows.

    Subtask tables are written before ``request_db``, so a run interrupted
    between the two leaves requests unreviewed and the next run redoes them
    (a row is replaced, never duplicated). ``request_db`` is written only on
    the revision it was read at, and read again otherwise, so requests the
    Space adds in the meantime are kept.

    Args:
        dataset_repo: The leaderboard dataset repository.
        token: Hugging Face token with write access to ``dataset_repo``;
            ``None`` uses the logged-in one. Never logged.
        dry_run: Print the planned changes and write nothing.
        subtask_map: The :class:`SubtaskMap`; ``None`` lists nothing.
        model_ids: Process only the requests of these models; ``None``
            processes every request.
        store: Object with ``read_table``, ``write_table`` and
            ``update_table`` (default :class:`HubStore`); for tests.
        fetch: Model fetcher (default :class:`HubModelFetcher`); for tests.
        now: Review time; defaults to the current UTC time.

    Returns:
        The :class:`JobReport`.

    Examples:
        >>> process_requests("me/leaderboard_test", dry_run=True,
        ...                  subtask_map=SubtaskMap.from_dict(
        ...                      {"tasks": {"esp2_spk": "spk"},
        ...                       "subtasks": [{"task": "spk",
        ...                                     "test_set": "vox1_o",
        ...                                     "subtask_id": "vox1_o"}]}),
        ...                  )  # doctest: +SKIP
    """
    subtask_map = subtask_map or SubtaskMap({}, [])
    store = store if store is not None else HubStore(dataset_repo, token)
    fetch = fetch if fetch is not None else HubModelFetcher(token)
    now = now or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report = JobReport()

    requests = store.read_table("request_db")
    rankings = {}
    try:
        subtasks = store.read_table("sub_task_db").rows
    except LookupError:
        subtasks = []
    for st in subtasks:
        ranking = parse_sort_metric(st.get("metrics"))
        if ranking is not None:
            rankings[f"{st['sub_task_id']}_db"] = ranking
    changed, status = plan_updates(
        requests,
        fetch,
        store.read_table,
        subtask_map,
        now,
        report,
        model_ids=model_ids,
        rankings=rankings,
    )

    def check() -> List[str]:
        """Check the tables as this run leaves them."""
        return check_tables(subtasks, lambda c: changed.get(c) or store.read_table(c))

    if dry_run:
        report.warnings = check()
        for line in report.changes or ["nothing to do"]:
            print(f"[dry run] {line}")
        for line in report.warnings:
            print(f"[dry run] warning, correct the dataset by hand: {line}")
        for line in report.unrouted:
            print(f"[dry run] not routed, request left open: {line}")
        for line in report.errors:
            print(f"[dry run] error, left for the next run: {line}")
        return report

    for config, table in changed.items():
        store.write_table(config, table, f"leaderboard job: update {config}")
        report.written.append(config)
    if status:
        if store.update_table(
            "request_db",
            lambda table: apply_request_status(table, status),
            "leaderboard job: review requests",
        ):
            report.written.append("request_db")
    report.warnings = check()  # after the writes, which it must not hold up
    for line in report.changes:
        logger.info(line)
    for line in report.warnings:
        logger.warning("correct the dataset by hand: %s", line)
    for line in report.unrouted:
        logger.warning("not routed, request left open: %s", line)
    for line in report.errors:
        logger.warning("left for the next run: %s", line)
    return report
