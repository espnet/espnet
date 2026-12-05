"""Resolve and persist ESPnet3 stage-instance configs in the directory tree.

Each concrete stage instance is identified by StageSpec.log_dir. The full
resolved config is stored directly in that directory as stage-name.yaml.
Parent stage snapshots are found by following directory-valued config keys,
not through a separate experiment config registry.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Tuple

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError, MissingMandatoryValue

from espnet3.contract.stages import resolve_config_roles, resolve_stage_log_dir
from espnet3.utils.run_utils import ConfigError, resolve_loaded_configs
from espnet3.utils.stage_cli import build_stage_flag_parser

logger = logging.getLogger(__name__)


def _own_config_for(
    spec, configs_by_role: Mapping[str, Optional[DictConfig]]
) -> Optional[DictConfig]:
    """Return the config contributed by the role or roles owned by one stage."""
    parts = [configs_by_role.get(role) for role in resolve_config_roles(spec.config)]
    parts = [part for part in parts if part is not None]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    merged = {}
    for part in parts:
        _merge_top_level(merged, OmegaConf.to_container(part, resolve=False))
    return OmegaConf.create(merged)


def _in_scope_specs(system_cls: type, requested_stages: Iterable[str]) -> tuple:
    """Return declared stages up to the last requested stage."""
    requested = list(requested_stages)
    if not requested:
        return ()
    names = [spec.name for spec in system_cls.stages]
    unknown = [stage for stage in requested if stage not in names]
    if unknown:
        raise ConfigError(
            f"{system_cls.__name__} has no stage(s) {unknown}; "
            f"declared stages are {names}"
        )
    last = max(names.index(stage) for stage in requested)
    return system_cls.stages[: last + 1]


def _snapshot_path(directory: Path, stage: str) -> Path:
    """Return the full-config snapshot path for a stage instance directory."""
    return Path(directory) / f"{stage}.yaml"


def _load_snapshot(path: Path, stage: str) -> DictConfig:
    """Load a full stage-instance snapshot with a useful error."""
    try:
        config = OmegaConf.load(path)
    except Exception as exc:
        raise ConfigError(
            f"stage {stage!r}: could not read saved config snapshot at {path}: {exc}"
        ) from exc
    if not isinstance(config, DictConfig):
        raise ConfigError(
            f"stage {stage!r}: expected a mapping in saved config snapshot {path}"
        )
    return config


def _top_level_differences(left: DictConfig, right: DictConfig) -> list[str]:
    """Return top-level keys whose unresolved values differ."""
    a = OmegaConf.to_container(left, resolve=False)
    b = OmegaConf.to_container(right, resolve=False)
    keys = set(a or {}) | set(b or {})
    return sorted(key for key in keys if (a or {}).get(key) != (b or {}).get(key))


def _merge_top_level(target: dict, payload: Mapping) -> None:
    """Merge top-level keys without erasing inherited values with null.

    Recipe configs often leave a key present but empty to mean "inherit".
    A child-stage null therefore does not replace a non-null value already
    established by its selected parent stage. A concrete child value still
    overrides the parent normally.
    """
    for key, value in payload.items():
        if value is None and target.get(key) is not None:
            continue
        target[key] = value


def _apply_overrides(config: DictConfig, overrides: Mapping[str, str]) -> None:
    """Apply canonical directory CLI overrides as strings."""
    for key, value in overrides.items():
        OmegaConf.update(config, key, str(value), merge=False)


def _resolve(stage: str, config: DictConfig, directory_help: str) -> None:
    """Resolve one effective config and report missing directory context clearly."""
    try:
        resolve_loaded_configs(config)
    except ConfigError as exc:
        raise ConfigError(
            f"{stage} config cannot be resolved. Set its parent directory/config "
            f"explicitly or point to a saved stage instance.\n{directory_help}\n{exc}"
        ) from exc


def _directory_from(
    spec,
    config: Optional[DictConfig],
    overrides: Mapping[str, str],
) -> Optional[Path]:
    """Resolve the directory that identifies one stage instance."""
    if spec.log_dir and spec.log_dir in overrides:
        return Path(overrides[spec.log_dir])
    if config is None:
        return None
    try:
        return resolve_stage_log_dir(config, spec)
    except (InterpolationResolutionError, MissingMandatoryValue):
        return None


def resolve_stage_configs(
    system_cls: type,
    requested_stages: Iterable[str],
    configs_by_role: Mapping[str, Optional[DictConfig]],
    cli_dir_overrides: Mapping[str, "str | Path"],
) -> Tuple[Dict[str, DictConfig], Dict[str, Tuple[str, ...]], set[str]]:
    """Resolve configs by following the filesystem tree of stage directories.

    A saved stage is read from its stage log directory. There is no secondary
    experiment config registry. Sibling inference or metrics trials therefore
    remain independent filesystem nodes.

    For an unrequested predecessor, a saved snapshot wins over an explicitly
    supplied role config because the snapshot records what actually produced
    the child artifact. When the two differ, a warning names the differing
    top-level keys instead of silently ignoring the supplied config.
    """
    requested = set(requested_stages)
    specs = _in_scope_specs(system_cls, requested)
    if not specs:
        return {}, {}, set()

    overrides = {
        key: str(value) for key, value in cli_dir_overrides.items() if value is not None
    }
    own = {spec.name: _own_config_for(spec, configs_by_role) for spec in specs}
    loaded: Dict[str, DictConfig] = {}
    loaded_paths: Dict[str, Path] = {}
    context = {}
    for spec in specs:
        if own[spec.name] is not None:
            _merge_top_level(
                context, OmegaConf.to_container(own[spec.name], resolve=False)
            )
    explicit_context_keys = set(context)
    context_config = OmegaConf.create(context)
    _apply_overrides(context_config, overrides)
    context_source_index = {key: len(specs) for key in explicit_context_keys}
    directory_owner = {
        spec.log_dir: index
        for index, spec in enumerate(specs)
        if spec.log_dir is not None
    }

    # Iterate because a child snapshot may reveal its parent's directory.
    # Example: measure.yaml -> inference_dir -> infer.yaml -> exp_dir -> train.yaml.
    for _ in range(len(specs) + 1):
        running = {}
        for spec_index, spec in enumerate(specs):
            source = loaded.get(spec.name)
            if source is None:
                source = own[spec.name]
            if source is not None:
                _merge_top_level(running, OmegaConf.to_container(source, resolve=False))
            partial = OmegaConf.create(running)
            _apply_overrides(partial, overrides)

            # Descendant snapshots record authoritative ancestor directories.
            # Consult that provenance context before stage-local downstream
            # hints accumulated in `partial`.
            directory = _directory_from(spec, context_config, overrides)
            if directory is None:
                directory = _directory_from(spec, partial, overrides)
            if directory is None:
                continue

            path = _snapshot_path(directory, spec.name)
            if path.is_file() and loaded_paths.get(spec.name) != path:
                loaded[spec.name] = _load_snapshot(path, spec.name)
                loaded_paths[spec.name] = path
                # A full child snapshot carries the directories of its parents.
                # Feed those hints into the next discovery pass so replay can
                # start from any leaf directory.
                child_context = OmegaConf.to_container(loaded[spec.name], resolve=False)
                for key, value in child_context.items():
                    if key in overrides:
                        continue

                    owner_index = directory_owner.get(key)
                    is_ancestor_directory = (
                        owner_index is not None and owner_index < spec_index
                    )
                    if key in explicit_context_keys and not is_ancestor_directory:
                        continue

                    # A later stage is a more specific provenance source for
                    # its ancestors. Never let an earlier-stage snapshot
                    # overwrite a directory recorded by a selected descendant.
                    if spec_index < context_source_index.get(key, -1):
                        continue
                    OmegaConf.update(context_config, key, value, merge=False)
                    context_source_index[key] = spec_index

    # Validate only real parent links. Full snapshots may contain directory
    # keys for later stages because several stages share one config role; those
    # downstream hints are not provenance and must not prevent branching.
    spec_index = {spec.name: index for index, spec in enumerate(specs)}
    directory_owner_specs = {
        spec.log_dir: spec for spec in specs if spec.log_dir is not None
    }

    for stage, snapshot in loaded.items():
        child_index = spec_index[stage]

        # If both a child and one of its saved ancestors are loaded, the
        # child's recorded parent directory must point at that exact ancestor.
        for key, parent_spec in directory_owner_specs.items():
            parent_index = spec_index[parent_spec.name]
            if parent_index >= child_index:
                continue
            saved_parent = OmegaConf.select(snapshot, key)
            parent_path = loaded_paths.get(parent_spec.name)
            if saved_parent and parent_path is not None:
                expected = parent_path.parent
                if Path(str(saved_parent)).resolve() != expected.resolve():
                    raise ConfigError(
                        f"saved stage {stage!r} at {loaded_paths[stage]} records "
                        f"parent {key}={saved_parent!r}, but the selected "
                        f"{parent_spec.name!r} node is {expected}"
                    )

        # CLI overrides for ancestor directories are provenance. An override
        # for a later-stage directory is a new child branch and is allowed.
        own_spec = specs[child_index]
        for key, value in overrides.items():
            parent_spec = directory_owner_specs.get(key)
            if parent_spec is None:
                continue
            parent_index = spec_index[parent_spec.name]
            if parent_index >= child_index or key == own_spec.log_dir:
                continue
            saved = OmegaConf.select(snapshot, key)
            if saved and Path(str(saved)).resolve() != Path(str(value)).resolve():
                raise ConfigError(
                    f"saved stage {stage!r} at {loaded_paths[stage]} records "
                    f"parent {key}={saved!r}, but the command line selects "
                    f"{value!r}"
                )

    requested_role_sets = {
        tuple(resolve_config_roles(spec.config))
        for spec in specs
        if spec.name in requested
    }

    for spec in specs:
        if spec.name in requested:
            continue
        # One role can intentionally drive several stages (e.g. training is
        # shared by create_dataset/collect_stats/train). Differences between a
        # saved predecessor and the new config are expected when the same role
        # is being used to create a new downstream branch, so do not warn.
        if tuple(resolve_config_roles(spec.config)) in requested_role_sets:
            continue
        if spec.name in loaded and own[spec.name] is not None:
            differences = _top_level_differences(loaded[spec.name], own[spec.name])
            if differences:
                logger.warning(
                    "%s config supplied on the command line differs from the saved "
                    "stage instance at %s. Because %s is not requested, the saved "
                    "config is used to preserve provenance. Differing top-level "
                    "keys: %s",
                    spec.name,
                    loaded_paths[spec.name],
                    spec.name,
                    ", ".join(differences),
                )

    directory_help = build_stage_flag_parser(system_cls.stages).format_help()
    stage_configs: Dict[str, DictConfig] = {}
    own_keys: Dict[str, Tuple[str, ...]] = {}
    available = set()

    selected = {}
    for spec in specs:
        if spec.name not in requested and spec.name in loaded:
            contribution = loaded[spec.name]
        elif own[spec.name] is not None:
            contribution = own[spec.name]
        else:
            contribution = loaded.get(spec.name)
        selected[spec.name] = contribution

    for index, spec in enumerate(specs):
        # A role such as "training" is reused by create_dataset,
        # train_tokenizer, collect_stats and train. When the current stage has
        # its own config, full snapshots from earlier stages with that same
        # role must not leak stale model-specific keys into the new variant.
        # Keep only those predecessors' stage-directory keys as provenance.
        current_role_key = tuple(resolve_config_roles(spec.config))
        has_own_config = own[spec.name] is not None

        latest_for_roles = {}
        for previous_index, previous_spec in enumerate(specs[:index]):
            role_key = tuple(resolve_config_roles(previous_spec.config))
            if has_own_config and role_key == current_role_key:
                continue
            if selected[previous_spec.name] is not None:
                latest_for_roles[role_key] = previous_index

        running = {}
        for previous_index, previous_spec in enumerate(specs[:index]):
            role_key = tuple(resolve_config_roles(previous_spec.config))
            contribution = selected[previous_spec.name]

            if has_own_config and role_key == current_role_key:
                if contribution is not None and previous_spec.log_dir:
                    value = OmegaConf.select(contribution, previous_spec.log_dir)
                    if value is not None:
                        directory_only = OmegaConf.create({})
                        OmegaConf.update(
                            directory_only,
                            previous_spec.log_dir,
                            value,
                            merge=False,
                        )
                        _merge_top_level(
                            running,
                            OmegaConf.to_container(directory_only, resolve=False),
                        )
                continue

            if latest_for_roles.get(role_key) != previous_index:
                continue
            if contribution is not None:
                _merge_top_level(
                    running, OmegaConf.to_container(contribution, resolve=False)
                )

        contribution = selected[spec.name]
        if contribution is not None:
            payload = OmegaConf.to_container(contribution, resolve=False)
            _merge_top_level(running, payload)
            own_keys[spec.name] = tuple(payload)
            available.add(spec.name)
        else:
            own_keys[spec.name] = ()

        current = OmegaConf.create(running)
        _apply_overrides(current, overrides)

        if spec.name in requested:
            _resolve(spec.name, current, directory_help)
        else:
            try:
                _resolve(spec.name, current, directory_help)
            except ConfigError:
                pass

        stage_configs[spec.name] = current

    return stage_configs, own_keys, available


def build_stage_configs(
    system_cls: type,
    configs_by_role: Mapping[str, Optional[DictConfig]],
    *,
    exp_dir: Optional[Path],
    upto: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, DictConfig], Dict[str, Tuple[str, ...]]]:
    """Compatibility wrapper around resolve_stage_configs."""
    requested = list(upto) if upto is not None else [s.name for s in system_cls.stages]
    configs, own_keys, _ = resolve_stage_configs(
        system_cls,
        requested,
        configs_by_role,
        {"exp_dir": str(exp_dir)} if exp_dir is not None else {},
    )
    return configs, own_keys


def snapshot_config(
    log_dir,
    stage,
    resolved,
    *,
    dry_run: bool = False,
    is_rank0: bool = True,
) -> Optional[Path]:
    """Persist the full resolved config in the stage-instance directory."""
    if dry_run or not is_rank0 or not log_dir:
        return None

    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = _snapshot_path(directory, stage)
    new_text = OmegaConf.to_yaml(resolved, resolve=True)

    if path.exists():
        old_text = path.read_text(encoding="utf-8")
        if old_text == new_text:
            return path
        history = directory / ".config_history"
        history.mkdir(parents=True, exist_ok=True)
        previous = history / f"{stage}.{int(time.time())}.yaml"
        shutil.copy2(path, previous)
        logger.info("%s config changed; previous snapshot kept at %s", stage, previous)

    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(new_text, encoding="utf-8")
    os.replace(tmp, path)
    return path


__all__ = [
    "build_stage_configs",
    "resolve_stage_configs",
    "snapshot_config",
]
