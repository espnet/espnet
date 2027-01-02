"""Small helpers shared by the Atlas runtime and stages."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import tempfile
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf


def get_utc_now() -> str:
    """Return the current UTC time as a second-precision ISO-8601 string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_utc(text: str) -> datetime:
    """Parse an ISO timestamp as an aware UTC datetime."""
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def hours_since(text: str) -> float:
    """Return the hours elapsed since the ISO timestamp ``text``."""
    elapsed = datetime.now(timezone.utc) - parse_utc(text)
    return max(0.0, elapsed.total_seconds() / 3600)


def modified_time(path: Path) -> float:
    """Return a file's modification time, for sorting paths by recency."""
    return path.stat().st_mtime


def to_plain_data(value: Any, resolve: bool = True) -> Any:
    """Recursively convert dataclasses/OmegaConf configs/paths to plain data."""
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=resolve)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(key): to_plain_data(item, resolve=resolve)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [to_plain_data(item, resolve=resolve) for item in value]
    return value


def write_text_atomically(path: Path, text: str) -> None:
    r"""Write text to a file atomically via a sibling temp file and rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp_path, path)
    except Exception:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise


def write_json(path: Path, data: Any) -> Path:
    """Write ``data`` as pretty JSON, creating parent directories."""
    write_text_atomically(
        path, json.dumps(data, ensure_ascii=False, indent=2, default=str)
    )
    return Path(path)


def read_csv(path: Path) -> list[dict]:
    """Read a CSV file as dict rows; a missing file is an empty table."""
    path = Path(path)
    if not path.exists():
        return []
    csv.field_size_limit(max(csv.field_size_limit(), path.stat().st_size))
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames, rows) -> None:
    """Atomically write dict ``rows`` as a CSV file with ``fieldnames``."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames))
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomically(path, buffer.getvalue())


def save_yaml(path: Path, data: Any, resolve: bool = True) -> None:
    """Atomically write data to a YAML file."""
    config = OmegaConf.create(to_plain_data(data, resolve=resolve))
    write_text_atomically(path, OmegaConf.to_yaml(config, resolve=resolve))


def flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dict into a single level using dotted keys."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        joined = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_dict(value, joined))
        else:
            flat[joined] = value
    return flat


def apply_dotted_patch(config, patch: dict):
    """Set each dotted key of ``patch`` on ``config`` in place, and return it."""
    for key, value in patch.items():
        OmegaConf.update(config, key, value, merge=False, force_add=True)
    return config


def convert_pairs_to_dict(pairs: list[dict]) -> dict:
    """Turn an agent's ``[{"key": k, "value": v}, ...]`` list into ``{k: v}``."""
    return {pair["key"]: pair["value"] for pair in pairs}


def normalize_patch_key(key: str) -> str:
    """Normalize OmegaConf bracket notation (e.g. ``a[b]``) to dotted paths."""
    normalized = re.sub(r"\[\s*['\"]?([^\]'\"]+)['\"]?\s*\]", r".\1", str(key))
    return re.sub(r"\.+", ".", normalized).strip(".")


def split_patch_by_search_space(patch: dict, search_space) -> tuple[dict, list[str]]:
    """Split a config patch into allowed keys and keys the search space rules out."""

    def rules(name):
        if isinstance(search_space, dict):
            return search_space.get(name, []) or []
        return getattr(search_space, name, []) or []

    allowed = [normalize_patch_key(pattern) for pattern in rules("allowed_keys")]
    denied = [normalize_patch_key(pattern) for pattern in rules("denied_keys")]
    kept: dict = {}
    removed: list[str] = []
    for raw_key, value in patch.items():
        key = str(raw_key)
        normalized_key = normalize_patch_key(key)
        is_denied = any(
            fnmatch(normalized_key, pattern) or fnmatch(key, pattern)
            for pattern in denied
        )
        is_allowed = not allowed or any(
            fnmatch(normalized_key, pattern) for pattern in allowed
        )
        if is_denied or not is_allowed:
            removed.append(key)
        else:
            kept[normalized_key] = value
    return kept, removed


def read_optional(path: Path) -> str:
    """Read a text file, or return an empty string if it does not exist."""
    return path.read_text(encoding="utf-8") if path.is_file() else ""
