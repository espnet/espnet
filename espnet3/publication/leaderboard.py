"""Turn a published model's ``metrics.json`` into an ESPnet leaderboard row.

The ESPnet leaderboard (the Hugging Face Space ``espnet/TheESPnetLeaderBoard``)
shows one table per subtask. A row holds ``model_id``, ``params`` (whole
millions, as text), ``url`` and one column per score, named
``<test set>:<metric>``. The scores are read from the ``metrics.json`` that
the ``measure`` stage writes and ``pack_model`` copies into the bundle::

    {"<metric class path>": {"<test set>": {"<metric>": <number>, ...}}}

Nothing here evaluates a model. The functions only read files a model
repository already has, so they need no network access themselves.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional

HF_URL = "https://huggingface.co/"

# "- Total parameters: `28,532,866`" in the model card pack_model writes
# (espnet3/utils/publication_utils.py).
_TOTAL_PARAMS = re.compile(r"Total parameters:\s*`?([\d,]+)`?")


class LeaderboardError(ValueError):
    """A model cannot be listed; the message says why, for its request."""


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
        return int(match.group(1).replace(",", ""))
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
) -> Dict[str, Any]:
    """Build the leaderboard row of a model from its ``metrics.json``.

    Every number of every listed test set becomes a column
    ``<test set>:<metric>``. ``params`` is the parameter count in whole
    millions, as text (``""`` when unknown), which is what the Space's
    "Parameters (M)" column parses with ``int()``.

    Args:
        model_id: Hugging Face repository id, ``namespace/name``.
        metrics: Parsed ``metrics.json`` (see :func:`read_metrics`).
        meta: Parsed ``meta.yaml`` of the bundle, or ``None``.
        readme: Text of the model card, used when ``meta`` has no
            ``num_params``.
        test_sets: Test sets to include; ``None`` includes all of them.

    Returns:
        ``{"model_id", "params", "url", "<test set>:<metric>": float, ...}``,
        with the score columns sorted by name.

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

    num_params = read_num_params(meta, readme)
    params = "" if num_params is None else str(round(num_params / 1e6))
    row: Dict[str, Any] = {
        "model_id": model_id,
        "params": params,
        "url": HF_URL + model_id,
    }
    row.update(sorted(scores.items()))
    return row
