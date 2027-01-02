"""Small helpers shared by the Atlas runtime and stages."""

from __future__ import annotations

import csv
import io
import os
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


def to_plain_data(value: Any, resolve: bool = True) -> Any:
    """Recursively convert dataclasses/OmegaConf configs/paths to plain data."""
    if is_dataclass(value):
        return {k: to_plain_data(v, resolve=resolve) for k, v in asdict(value).items()}
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=resolve)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_plain_data(v, resolve=resolve) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_data(v, resolve=resolve) for v in value]
    return value


def write_text_atomically(path: Path, text: str) -> None:
    r"""Write text to a file atomically via a sibling temp file and rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp_path, path)
    except Exception:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise


def read_csv(path: Path) -> list[dict]:
    """Read a CSV file as dict rows; a missing file is an empty table."""
    path = Path(path)
    if not path.exists():
        return []
    csv.field_size_limit(max(csv.field_size_limit(), path.stat().st_size))
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames, rows) -> None:
    """Atomically write dict ``rows`` as a CSV file with ``fieldnames``."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames))
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomically(path, buffer.getvalue())


def save_yaml(path: Path, data: Any, resolve: bool = True) -> None:
    """Atomically write data to a YAML file."""
    plain = to_plain_data(data, resolve=resolve)
    cfg = OmegaConf.create(plain)
    yaml_text = OmegaConf.to_yaml(cfg, resolve=resolve)
    write_text_atomically(path, yaml_text)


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


def apply_dotted_patch(cfg, patch: dict):
    """Set each dotted key of ``patch`` on ``cfg`` in place, and return ``cfg``."""
    for key, value in patch.items():
        OmegaConf.update(cfg, key, value, merge=False, force_add=True)
    return cfg


def convert_pairs_to_dict(pairs: list[dict]) -> dict:
    """Turn an agent's ``[{"key": k, "value": v}, ...]`` list into ``{k: v}``."""
    return {pair["key"]: pair["value"] for pair in pairs}


def normalize_patch_key(key: str) -> str:
    """Normalize OmegaConf bracket notation (e.g. ``a[b]``) to dotted paths."""
    import re

    normalized = re.sub(r"\[\s*['\"]?([^\]'\"]+)['\"]?\s*\]", r".\1", str(key))
    return re.sub(r"\.+", ".", normalized).strip(".")


def split_patch_by_search_space(patch: dict, search_space) -> tuple[dict, list[str]]:
    """Split a config patch into allowed keys and keys the search space rules out."""

    def rules(name):
        if isinstance(search_space, dict):
            return search_space.get(name, []) or []
        return getattr(search_space, name, []) or []

    allowed = [normalize_patch_key(p) for p in rules("allowed_keys")]
    denied = [normalize_patch_key(p) for p in rules("denied_keys")]
    kept: dict = {}
    removed: list[str] = []
    for raw_key, value in patch.items():
        key = str(raw_key)
        norm_key = normalize_patch_key(key)
        if any(fnmatch(norm_key, p) or fnmatch(key, p) for p in denied) or (
            allowed and not any(fnmatch(norm_key, p) for p in allowed)
        ):
            removed.append(key)
        else:
            kept[norm_key] = value
    return kept, removed


def read_optional(path: Path) -> str:
    """Read a text file, or return an empty string if it does not exist."""
    return path.read_text(encoding="utf-8") if path.is_file() else ""
