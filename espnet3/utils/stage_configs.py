"""Resolve and save configuration across a system's stages.

Stage configs inherit earlier settings in declaration order by whole-key
replacement. Executed stages persist full snapshots at their declared log
directories. Reading a preceding
stage never runs or persists it; no separate experiment-context file is used.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Tuple

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError, MissingMandatoryValue

from espnet3.contract.stages import (
    resolve_config_roles,
)
from espnet3.utils.config_utils import convert_to_dict
from espnet3.utils.run_utils import ConfigError, resolve_loaded_configs
from espnet3.utils.stage_cli import build_stage_flag_parser

logger = logging.getLogger(__name__)


def _snapshot_filename(stage: str) -> str:
    """Return the persisted resolved config filename for ``stage``."""
    return f"{stage}_resolved.yaml"


def _own_config_for(
    spec, configs_by_role: Mapping[str, Optional[DictConfig]]
) -> Optional[DictConfig]:
    """Return a stage's own config: its single role's, or all given roles merged.

    `StageSpec.config` is usually a single role, and this is just
    `configs_by_role.get(spec.config)`. When it names more than one role
    (e.g. `("training", "publication")`), the given roles' own configs are
    merged (whole-top-level-key replacement, later role wins), so a stage
    needing more than one role still gets a single config to run with -
    the other roles' keys still reach it the normal way too, via
    the stage order, so this only matters for a role
    that is not also an earlier stage's own role.
    """
    parts = [configs_by_role.get(role) for role in resolve_config_roles(spec.config)]
    parts = [part for part in parts if part is not None]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    merged: dict = {}
    for part in parts:
        merged.update(OmegaConf.to_container(part, resolve=False))
    return OmegaConf.create(merged)


def build_stage_configs(
    system_cls: type,
    configs_by_role: Mapping[str, Optional[DictConfig]],
    *,
    exp_dir: Optional[Path],
    upto: Optional[Iterable[str]] = None,
) -> Dict[str, DictConfig]:
    """Resolve each requested stage's config, inheriting from the earlier ones.

    Earlier settings come from supplied configs or saved
    ``<stage>_resolved.yaml`` snapshots. Later stages inherit the resolved
    settings from this call.

    Args:
        system_cls: The system class whose declared `stages` sets the
            inheritance order.
        configs_by_role: Each config role's own config (as loaded, not
            yet resolved), or `None` for a role nothing was given for.
        exp_dir: Fallback directory for locating saved stage snapshots.
        upto: Stage names actually requested this run. Stages declared
            after all of them are not resolved at all, so an unrelated
            later stage's missing identity never stops this call.

    Returns:
        Mapping keyed by stage name containing the resolved config each
        stage should run with.

    Raises:
        ConfigError: A stage's merged config has an unresolved
            interpolation; see :func:`~espnet3.utils.run_utils.resolve_loaded_configs`.

    Examples:
        >>> from espnet3.contract.stages import StageSpec
        >>> class ExampleSystem:
        ...     stages = (
        ...         StageSpec(name="train", config="training"),
        ...         StageSpec(name="infer", config="inference"),
        ...     )
        >>> configs = {
        ...     "training": OmegaConf.create(
        ...         {"exp_tag": "t", "exp_dir": "./exp/${exp_tag}"}
        ...     ),
        ...     "inference": OmegaConf.create(
        ...         {"inference_dir": "${exp_dir}/infer"}
        ...     ),
        ... }
        >>> stage_configs = build_stage_configs(
        ...     ExampleSystem, configs, exp_dir=None
        ... )
        >>> stage_configs["infer"].inference_dir
        './exp/t/infer'
    """
    requested = list(upto) if upto is not None else [s.name for s in system_cls.stages]
    configs, _ = resolve_stage_configs(
        system_cls, requested, configs_by_role, {}, search_root=exp_dir
    )
    return configs


def snapshot_config(
    log_dir,
    stage,
    resolved,
    *,
    dry_run=False,
    is_rank0=True,
):
    """Persist the full resolved config for a stage as ``<stage>_resolved.yaml``.

    Writes the complete merged, resolved configuration atomically to
    ``<log_dir>/<stage>_resolved.yaml``. When an existing snapshot differs,
    copies the previous file into ``<log_dir>/.config_history/`` before
    replacing it.

    Args:
        log_dir: Stage log directory where the snapshot should be written.
            If falsy, no file is written.
        stage: Stage name (e.g., ``"train"``, ``"infer"``, ``"measure"``).
        resolved: Resolved stage configuration to persist.
        dry_run: When ``True``, skip writing the snapshot.
        is_rank0: When ``False``, skip writing so non-zero ranks do not race.

    Returns:
        Path to the written ``<stage>_resolved.yaml`` file, or ``None`` if
        writing was skipped.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = snapshot_config(tmp, "train", OmegaConf.create({"seed": 0}))
        ...     path.name
        'train_resolved.yaml'
    """
    if dry_run:
        logger.debug("dry_run: skipping snapshot write for stage %s", stage)
        return
    if not is_rank0:
        logger.debug(
            "rank!=0: skipping snapshot write for stage %s in distributed execution",
            stage,
        )
        return
    if not log_dir:
        logger.debug("log_dir not set for stage %s: skipping snapshot write", stage)
        return

    snapshot_path = Path(log_dir) / _snapshot_filename(stage)
    try:
        new_yaml = OmegaConf.to_yaml(resolved, resolve=True)
    except Exception as exc:
        logger.warning(
            "Failed to serialize resolved config for stage %s: %s", stage, exc
        )
        return

    backup_needed = snapshot_path.exists()
    if backup_needed:
        try:
            existing = OmegaConf.load(snapshot_path)
            if OmegaConf.to_container(
                existing, resolve=False
            ) == OmegaConf.to_container(resolved, resolve=False):
                backup_needed = False
        except Exception:
            pass

    if backup_needed and snapshot_path.exists():
        history_dir = Path(log_dir) / ".config_history"
        history_dir.mkdir(parents=True, exist_ok=True)
        timestamp = int(time.time())
        history_path = history_dir / f"{stage}_resolved.{timestamp}.yaml"
        shutil.copy2(str(snapshot_path), str(history_path))
        logger.info(
            "%s: config snapshot differs from previous run; backed up history to %s",
            stage,
            history_path,
        )

    tmp_path = snapshot_path.with_suffix(".yaml.tmp")
    try:
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(new_yaml, encoding="utf-8")
        os.replace(str(tmp_path), str(snapshot_path))
        logger.debug("Wrote snapshot: %s", snapshot_path)
        return snapshot_path
    except Exception as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        logger.error("Failed to write snapshot for stage %s: %s", stage, exc)
        raise


def _in_scope_stages(system_cls: type, requested_stage: str) -> Tuple:
    """Return `system_cls.stages` up to and including `requested_stage`.

    Raises:
        ConfigError: `requested_stage` is not declared on `system_cls`.
    """
    names = [spec.name for spec in system_cls.stages]
    if requested_stage not in names:
        raise ConfigError(
            f"stage {requested_stage!r} is not declared on "
            f"{system_cls.__name__}.stages"
        )
    return system_cls.stages[: names.index(requested_stage) + 1]


def _resolve_config(stage, config, directory_keys, directory_help):
    """Resolve a stage, rejecting empty directory dependencies before expansion.

    Args:
        stage: Stage name included in configuration errors.
        config: Effective config, resolved in place.
        directory_keys: Directory keys declared by the system's StageSpec entries.
        directory_help: Help generated by the existing stage argument parser.

    Raises:
        ConfigError: A referenced directory is empty or an interpolation fails.

    Examples:
        >>> config = OmegaConf.create({"work_dir": "/tmp/job", "file": "${work_dir}/x"})
        >>> _resolve_config("example", config, {"work_dir"}, "--work-dir DIR")
        >>> config.file
        '/tmp/job/x'
    """

    def find_references(value):
        """Yield interpolation keys from unresolved config containers.

        Examples:
            >>> list(find_references({"file": "${work_dir}/x"}))
            ['work_dir']
        """
        if isinstance(value, dict):
            for item in value.values():
                yield from find_references(item)
        elif isinstance(value, list):
            for item in value:
                yield from find_references(item)
        elif isinstance(value, str):
            yield from re.findall(r"\$\{([\w.]+)\}", value)

    # Normalize only declared directory values; arbitrary user objects are not
    # silently converted. CLI values are strings before entering this resolver.
    for key in directory_keys:
        try:
            value = OmegaConf.select(config, key)
        except (InterpolationResolutionError, MissingMandatoryValue):
            continue
        if isinstance(value, Path):
            OmegaConf.update(config, key, str(value), merge=False)
    dependencies = (
        set(find_references(convert_to_dict(config, resolve=False))) & directory_keys
    )
    for key in sorted(dependencies):
        try:
            value = OmegaConf.select(config, key)
        except (InterpolationResolutionError, MissingMandatoryValue) as exc:
            raise ConfigError(
                f"{stage} config cannot resolve required directory {key!r}: "
                f"{exc}; set it in the config, inherit a saved config, or "
                f"use a directory option:\n{directory_help}"
            ) from exc
        if value is None or value == "":
            raise ConfigError(
                f"{stage} config cannot resolve required directory {key!r}; "
                f"set it in the config, inherit a saved config, or use "
                f"a directory option:\n{directory_help}"
            )
    try:
        resolve_loaded_configs({stage: config})
    except ConfigError as exc:
        if dependencies:
            raise ConfigError(f"{exc}\n{directory_help}") from exc
        raise


def resolve_stage_configs(
    system_cls: type,
    requested_stages: Iterable[str],
    configs_by_role: Mapping[str, Optional[DictConfig]],
    cli_dir_overrides: Mapping[str, "str | Path"],
    *,
    search_root: Optional[Path] = None,
    visited: Optional[set] = None,
) -> Tuple[Dict[str, DictConfig], set[str]]:
    """Resolve stage configs by inheriting from preceding resolved snapshots.

    Uses stage-order whole-key merging; requested stages use explicit configs,
    preceding stages prefer saved ``<stage>_resolved.yaml`` snapshots, and CLI
    directories win.

    Args:
        system_cls: System defining stage order, roles and directory keys.
        requested_stages: Stages to run; only their predecessors are included.
        configs_by_role: Unresolved role configs with defaults already merged.
        cli_dir_overrides: Canonical directory keys and CLI values.
        search_root: Legacy snapshot search root, not a config override.
        visited: Optional set populated with loaded stage/directory pairs.

    Returns:
        ``(stage_configs, available)``: resolved stage configs keyed by stage
        name, and the set of stages that contributed settings.

    Raises:
        ConfigError: Invalid stage/snapshot, missing required predecessor
            snapshot, or unresolved input.

    Examples:
        >>> from espnet3.contract.stages import StageSpec
        >>> class Example:
        ...     stages = (StageSpec(name="run", config="job"),)
        >>> configs = {"job": OmegaConf.create({"seed": 1})}
        >>> stage_configs, available = resolve_stage_configs(
        ...     Example, ["run"], configs, {}
        ... )
        >>> stage_configs["run"].seed
        1
    """
    requested = set(requested_stages)
    if not requested:
        return {}, set()
    names = [spec.name for spec in system_cls.stages]
    for stage in requested:
        _in_scope_stages(system_cls, stage)
    specs = system_cls.stages[: max(names.index(stage) for stage in requested) + 1]
    overrides = {
        key: str(value) for key, value in cli_dir_overrides.items() if value is not None
    }
    directory_keys = {spec.log_dir for spec in system_cls.stages if spec.log_dir}
    directory_help = build_stage_flag_parser(system_cls.stages).format_help()
    if visited is None:
        visited = set()
    own = {spec.name: _own_config_for(spec, configs_by_role) for spec in specs}
    loaded = {}
    loaded_paths = {}

    def assemble():
        running = {}
        result = {}
        available = set()
        for spec in specs:
            contribution = own[spec.name]
            # Optional preceding stages represent the saved run, when present;
            # executing stages use this run's explicitly supplied settings.
            if spec.name not in requested and spec.name in loaded:
                contribution = loaded[spec.name]
            elif contribution is None:
                contribution = loaded.get(spec.name)
            if contribution is not None:
                payload = convert_to_dict(contribution, resolve=False)
                available.add(spec.name)
                running.update(payload)
            current = OmegaConf.create(running)
            for key, value in overrides.items():
                OmegaConf.update(current, key, value, merge=False)
            # Freeze earlier resolved values before later stages override keys
            # they depended on. Unresolved optional inputs can be discovered on
            # a later pass, and requested stages are validated below.
            try:
                _resolve_config(spec.name, current, directory_keys, directory_help)
            except ConfigError:
                pass
            running = convert_to_dict(current, resolve=False)
            result[spec.name] = current
        return result, available

    # Search backwards from each requested stage. A <stage>_resolved.yaml
    # snapshot is a complete resolved config, so loading the nearest preceding
    # snapshot provides all earlier settings.
    for requested_name in names:
        if requested_name not in requested:
            continue
        end = names.index(requested_name)
        context = {}
        for spec in specs[: end + 1]:
            if own[spec.name] is not None:
                context.update(convert_to_dict(own[spec.name], resolve=False))
        context_config = OmegaConf.create(context)
        for key, value in overrides.items():
            OmegaConf.update(context_config, key, value, merge=False)
        for spec in reversed(specs[: end + 1]):
            if spec.name in requested and own[spec.name] is not None:
                continue
            try:
                directory = (
                    OmegaConf.select(context_config, spec.log_dir, default=None)
                    if spec.log_dir
                    else OmegaConf.select(context_config, "exp_dir", default=None)
                )
            except (InterpolationResolutionError, MissingMandatoryValue):
                directory = None
            if not directory and spec.log_dir == "exp_dir":
                directory = search_root
            if not directory:
                continue
            path = Path(directory) / _snapshot_filename(spec.name)
            if not path.is_file():
                # If the user explicitly pointed a CLI directory flag at a
                # preceding stage's log_dir (distinct from any requested
                # stage's own log_dir) and did not supply that stage's config
                # on the CLI, fail early with an actionable message instead of
                # silently ignoring the missing snapshot.
                requested_log_dirs = {
                    s.log_dir for s in specs if s.name in requested and s.log_dir
                }
                if (
                    spec.name not in requested
                    and own[spec.name] is None
                    and spec.log_dir
                    and spec.log_dir in overrides
                    and spec.log_dir not in requested_log_dirs
                ):
                    roles = resolve_config_roles(spec.config)
                    role_flags = ", ".join(f"--{role}_config" for role in roles)
                    raise ConfigError(
                        f"stage {requested_name!r}: expected saved config "
                        f"{path} for preceding stage {spec.name!r}, but it "
                        f"does not exist. Run stage {spec.name!r} first, "
                        f"supply its config ({role_flags}), or check the "
                        f"directory option:\n{directory_help}"
                    )
                continue
            try:
                snapshot = OmegaConf.load(path)
                if not isinstance(snapshot, DictConfig):
                    raise ValueError("expected a configuration mapping")
            except Exception as exc:
                raise ConfigError(
                    f"stage {spec.name!r}: could not read saved config "
                    f"snapshot at {path}: {exc}"
                ) from exc
            loaded[spec.name] = snapshot
            loaded_paths[spec.name] = path
            visited.add((spec.name, path.parent))
            break

    # Report overrides once, after snapshot discovery has settled.
    previous = {}
    for spec in specs:
        supplied = own[spec.name]
        snapshot = loaded.get(spec.name)
        if spec.name not in requested and snapshot is not None and supplied is not None:
            supplied_values = convert_to_dict(supplied, resolve=False)
            saved_values = convert_to_dict(snapshot, resolve=False)
            differing = sorted(
                key
                for key in supplied_values
                if key not in saved_values or supplied_values[key] != saved_values[key]
            )
            if differing:
                logger.warning(
                    "Stage %r uses saved config %s instead of supplied "
                    "settings for: %s",
                    spec.name,
                    loaded_paths[spec.name],
                    ", ".join(differing),
                )
        contribution = (
            snapshot
            if spec.name not in requested and snapshot is not None
            else supplied
        )
        if contribution is None:
            contribution = snapshot
        if contribution is not None:
            payload = convert_to_dict(contribution, resolve=False)
            changed = sorted(
                key
                for key in payload
                if key in previous and payload[key] != previous[key]
            )
            if changed and spec.name in requested:
                logger.warning(
                    "Stage %r overrides preceding stage settings: %s",
                    spec.name,
                    ", ".join(changed),
                )
            previous.update(payload)
        if spec.name in requested:
            for key, value in overrides.items():
                try:
                    existing = OmegaConf.select(
                        OmegaConf.create(previous), key, default=None
                    )
                except (InterpolationResolutionError, MissingMandatoryValue):
                    existing = None
                if existing is not None and str(existing) != value:
                    logger.warning(
                        "Stage %r: CLI directory %r overrides the config value.",
                        spec.name,
                        key,
                    )

    stage_configs, available = assemble()
    for spec in specs:
        config = stage_configs[spec.name]
        if spec.name in requested:
            _resolve_config(spec.name, config, directory_keys, directory_help)
        elif spec.name in available:
            try:
                _resolve_config(spec.name, config, directory_keys, directory_help)
            except ConfigError:
                # An unexecuted stage may need inputs supplied only to a later
                # stage. Its unresolved fields must not block that later stage.
                logger.warning(
                    "Preceding stage %r cannot resolve all settings yet; "
                    "validating the requested stages instead.",
                    spec.name,
                )
        elif spec.name not in requested:
            logger.warning(
                "Preceding stage %r has no saved or supplied config; continuing "
                "without inheriting its own settings.",
                spec.name,
            )
    return stage_configs, available
