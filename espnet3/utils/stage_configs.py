"""Resolve and save configuration across a system's stages.

Stage configs inherit earlier settings in declaration order by whole-key
replacement. Executed stages persist full snapshots at their declared log
directories. Reading a preceding
stage never runs or persists it; no separate experiment-context file is used.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Tuple

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError, MissingMandatoryValue

from espnet3.utils.config_utils import convert_to_dict
from espnet3.utils.stage_cli import add_stage_flags

logger = logging.getLogger(__name__)


class ConfigError(ValueError):
    """A config is missing what a stage needs, or fails to resolve.

    Examples:
        >>> raise ConfigError("train config needs model: block")
        Traceback (most recent call last):
        espnet3.utils.stage_configs.ConfigError: train config needs model: ...
    """


def _get_snapshot_filename(stage: str) -> str:
    """Return the persisted resolved config filename for ``stage``."""
    return f"{stage}_resolved.yaml"


def build_stage_configs(
    system_cls: type,
    configs_by_role: Mapping[str, Optional[DictConfig]],
    *,
    exp_dir: Optional[Path],
    upto: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, DictConfig], Dict[str, Tuple[str, ...]]]:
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
        ``(stage_configs, own_keys)``: the resolved config each stage should
        run with, and each stage's own (not merely inherited) top-level keys
        - the ones its own TEMPLATE-and-recipe config actually declares, used
        to drop leftovers from an earlier, different-role stage before
        writing a published bundle.

    Raises:
        ConfigError: A stage's merged config has an unresolved
            interpolation.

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
        >>> stage_configs, own_keys = build_stage_configs(
        ...     ExampleSystem, configs, exp_dir=None
        ... )
        >>> stage_configs["infer"].inference_dir
        './exp/t/infer'
        >>> own_keys["infer"]
        ('inference_dir',)
    """
    requested = (
        list(upto)
        if upto is not None
        else [stage_spec.name for stage_spec in system_cls.stages]
    )
    configs, _, own_keys = resolve_stage_configs(
        system_cls, requested, configs_by_role, {}, search_root=exp_dir
    )
    return configs, own_keys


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
    ``<log_dir>/<stage>_resolved.yaml``.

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
        >>> with tempfile.TemporaryDirectory() as temporary_dir:
        ...     path = snapshot_config(
        ...         temporary_dir, "train", OmegaConf.create({"seed": 0})
        ...     )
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

    snapshot_path = Path(log_dir) / _get_snapshot_filename(stage)
    try:
        new_yaml = OmegaConf.to_yaml(resolved, resolve=True)
    except Exception as error:
        logger.warning(
            "Failed to serialize resolved config for stage %s: %s", stage, error
        )
        return

    temporary_path = snapshot_path.with_suffix(".yaml.tmp")
    try:
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path.write_text(new_yaml, encoding="utf-8")
        os.replace(str(temporary_path), str(snapshot_path))
        logger.debug("Wrote snapshot: %s", snapshot_path)
        return snapshot_path
    except Exception as error:
        if temporary_path.exists():
            try:
                temporary_path.unlink()
            except Exception:
                pass
        logger.error("Failed to write snapshot for stage %s: %s", stage, error)
        raise


def _inherit_into(target: dict, payload: Mapping) -> None:
    """Merge one stage's own keys over the settings it inherits.

    A recipe writes a key with no value to say the stage takes whatever the
    preceding stages settled on: `inference.yaml` carries `exp_tag:` so that
    `${exp_dir}` names the training run it decodes, not `exp/None`. A key
    with a value still replaces the inherited one.
    """
    for key, value in payload.items():
        if value is None and target.get(key) is not None:
            continue
        target[key] = value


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
        OmegaConf.resolve(config)
    except Exception as exc:
        message = f"{stage} config cannot resolve an interpolation: {exc}"
        if dependencies:
            message = f"{message}\n{directory_help}"
        raise ConfigError(message) from exc


def resolve_stage_configs(
    system_cls: type,
    requested_stages: Iterable[str],
    configs_by_role: Mapping[str, Optional[DictConfig]],
    cli_dir_overrides: Mapping[str, "str | Path"],
    *,
    search_root: Optional[Path] = None,
    visited: Optional[set] = None,
) -> Tuple[Dict[str, DictConfig], set[str], Dict[str, Tuple[str, ...]]]:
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
        ``(stage_configs, available, own_keys)``: resolved stage configs
        keyed by stage name, the set of stages that contributed settings,
        and each stage's own (not merely inherited) top-level keys.

    Raises:
        ConfigError: Invalid stage/snapshot, missing required predecessor
            snapshot, or unresolved input.

    Examples:
        >>> from espnet3.contract.stages import StageSpec
        >>> class Example:
        ...     stages = (StageSpec(name="run", config="job"),)
        >>> configs = {"job": OmegaConf.create({"seed": 1})}
        >>> stage_configs, available, own_keys = resolve_stage_configs(
        ...     Example, ["run"], configs, {}
        ... )
        >>> stage_configs["run"].seed
        1
        >>> own_keys["run"]
        ('seed',)
    """
    requested = set(requested_stages)
    if not requested:
        return {}, set(), {}
    names = [spec.name for spec in system_cls.stages]
    for stage in requested:
        if stage not in names:
            raise ConfigError(
                f"stage {stage!r} is not declared on {system_cls.__name__}.stages"
            )
    specs = system_cls.stages[: max(names.index(stage) for stage in requested) + 1]
    overrides = {
        key: str(value) for key, value in cli_dir_overrides.items() if value is not None
    }
    directory_keys = {spec.log_dir for spec in system_cls.stages if spec.log_dir}
    directory_help = add_stage_flags(
        argparse.ArgumentParser(description="Stage directory options."),
        system_cls.stages,
    ).format_help()
    if visited is None:
        visited = set()
    own = {spec.name: configs_by_role.get(spec.config) for spec in specs}
    loaded = {}
    loaded_paths = {}

    def assemble():
        running = {}
        result = {}
        available = set()
        own_keys: Dict[str, Tuple[str, ...]] = {}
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
                _inherit_into(running, payload)
                # The keys this stage's own (TEMPLATE + recipe) config
                # actually declares, before any later stage's values land on
                # top. A key merely carried over from an earlier, different
                # stage - never touched by this stage's own config - is not
                # part of what this stage needs; `pack_model` uses this to
                # drop such leftovers before writing a bundle.
                own_keys[spec.name] = tuple(payload)
            else:
                own_keys[spec.name] = ()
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
        return result, available, own_keys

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
            path = Path(directory) / _get_snapshot_filename(spec.name)
            if not path.is_file():
                # If the user explicitly pointed a CLI directory flag at a
                # preceding stage's log_dir (distinct from any requested
                # stage's own log_dir) and did not supply that stage's config
                # on the CLI, fail early with an actionable message instead of
                # silently ignoring the missing snapshot.
                requested_log_dirs = {
                    stage_spec.log_dir
                    for stage_spec in specs
                    if stage_spec.name in requested and stage_spec.log_dir
                }
                if (
                    spec.name not in requested
                    and own[spec.name] is None
                    and spec.log_dir
                    and spec.log_dir in overrides
                    and spec.log_dir not in requested_log_dirs
                ):
                    role_flag = f"--{spec.config}_config"
                    raise ConfigError(
                        f"stage {requested_name!r}: expected saved config "
                        f"{path} for preceding stage {spec.name!r}, but it "
                        f"does not exist. Run stage {spec.name!r} first, "
                        f"supply its config ({role_flag}), or check the "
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
            # A key with no value inherits rather than overrides, so it is
            # not worth warning about (see _inherit_into).
            changed = sorted(
                key
                for key, value in payload.items()
                if key in previous
                and value != previous[key]
                and not (value is None and previous[key] is not None)
            )
            if changed and spec.name in requested:
                logger.warning(
                    "Stage %r overrides preceding stage settings: %s",
                    spec.name,
                    ", ".join(changed),
                )
            _inherit_into(previous, payload)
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

    stage_configs, available, own_keys = assemble()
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
    return stage_configs, available, own_keys
