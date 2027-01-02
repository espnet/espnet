"""Resolve and persist ESPnet3 stage-instance configs in the directory tree.

Each concrete stage instance is identified by StageSpec.log_dir. The full
resolved config is stored directly in that directory as stage-name.yaml.
Parent stage snapshots are found by following directory-valued config keys,
not through a separate experiment config registry.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Tuple

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import (
    InterpolationResolutionError,
    MissingMandatoryValue,
    OmegaConfBaseException,
)

from espnet3.contract.stages import resolve_config_roles, resolve_stage_log_dir
from espnet3.utils.run_utils import ConfigError
from espnet3.utils.stage_cli import build_stage_flag_parser

logger = logging.getLogger(__name__)

_OWN_KEYS_HEADER = "# espnet3 stage keys: "

# Training settings that determine the collected statistics and shape files.
# Runs may share one stats_dir only when these values are equal. Test sets and
# settings such as the encoder, optimizer and trainer are left out because
# collect_stats does not use them.
_STATS_KEYS = (
    "data_dir",
    "dataset_dir",
    "prepared_dir",
    "dataset._target_",
    "dataset.train",
    "dataset.valid",
    "dataset.preprocessor",
    "train_registered_specifier",
    "train_unregistered_specifier",
    "valid_registered_specifier",
    "valid_unregistered_specifier",
    "tokenizer",
    "fs",
    "collect_stats_train_mode",
    "model.fs",
    "model.preprocessor",
    "model.preprocessor_conf",
    "model.token_type",
    "model.token_list",
    "model.bpemodel",
    "model.src_token_type",
    "model.src_token_list",
    "model.src_bpemodel",
    "model.cleaner",
    "model.g2p",
    "model.frontend",
    "model.frontend_conf",
    "model.feats_extract_config",
)

# Settings in the native SpeechLM file named by speechlm_config that determine
# the collected lengths.
_SPEECHLM_STATS_KEYS = (
    "job_type",
    "multimodal_io",
    "preprocessor.audio_input",
    "preprocessor.audio_output",
)
# Settings inside multimodal_io that do not change the lengths.
_SPEECHLM_IGNORED_IO_KEYS = ("attn_implementation", "stream_weights")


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


def _load_snapshot(path: Path, stage: str) -> tuple[DictConfig, tuple[str, ...] | None]:
    """Load the full config and the stage's original keys, if recorded."""
    try:
        text = path.read_text(encoding="utf-8")
        config = OmegaConf.create(text)
        header = text.partition("\n")[0]
        keys = None
        if header.startswith(_OWN_KEYS_HEADER):
            keys = json.loads(header.removeprefix(_OWN_KEYS_HEADER))
            if not isinstance(keys, list) or not all(
                isinstance(key, str) and key in config.keys() for key in keys
            ):
                raise ValueError("invalid stage keys")
    except Exception as exc:
        raise ConfigError(
            f"stage {stage!r}: could not read saved config snapshot at {path}: {exc}"
        ) from exc
    if not isinstance(config, DictConfig):
        raise ConfigError(
            f"stage {stage!r}: expected a mapping in saved config snapshot {path}"
        )
    return config, tuple(keys) if keys is not None else None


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


def _set_dotted(target: dict, key: str, value) -> None:
    """Set a dotted key in a nested plain dict."""
    current = target
    parts = key.split(".")
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value


def _apply_overrides(config: DictConfig, overrides: Mapping[str, str]) -> None:
    """Apply canonical directory CLI overrides as strings."""
    for key, value in overrides.items():
        OmegaConf.update(config, key, str(value), merge=False)


def _resolve(stage: str, config: DictConfig, directory_help: str) -> None:
    """Resolve one effective config and report missing directory context clearly."""
    try:
        OmegaConf.resolve(config)
    except OmegaConfBaseException as exc:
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


def _discover_snapshots(
    specs: tuple,
    own: Mapping[str, Optional[DictConfig]],
    overrides: Mapping[str, str],
) -> tuple[Dict[str, DictConfig], Dict[str, Path], Dict[str, tuple[str, ...] | None]]:
    """Discover saved stage snapshots from explicit and descendant directories."""
    loaded: Dict[str, DictConfig] = {}
    loaded_paths: Dict[str, Path] = {}
    loaded_keys: Dict[str, tuple[str, ...] | None] = {}

    context = {}
    for spec in specs:
        if own[spec.name] is not None:
            _merge_top_level(
                context, OmegaConf.to_container(own[spec.name], resolve=False)
            )
    explicit_context_keys = set(context)
    context_config = OmegaConf.create(context)
    _apply_overrides(context_config, overrides)
    directory_owner = {
        spec.log_dir: index
        for index, spec in enumerate(specs)
        if spec.log_dir is not None
    }
    # Explicit non-directory values remain authoritative. Directory values
    # supplied through a role config are only hints: a selected descendant
    # snapshot may replace them with the ancestor directory it actually records.
    # CLI directory overrides remain authoritative and are handled separately.
    context_source_index = {
        key: (-1 if key in directory_owner else len(specs))
        for key in explicit_context_keys
    }

    # A child snapshot may reveal its parent's directory:
    # measure.yaml -> inference_dir -> infer.yaml -> exp_dir -> train.yaml.
    for _ in range(len(specs) + 1):
        discovered = False
        running = {}
        for spec_index, spec in enumerate(specs):
            source = loaded.get(spec.name)
            if source is None:
                source = own[spec.name]
            if source is not None:
                _merge_top_level(running, OmegaConf.to_container(source, resolve=False))
            partial = OmegaConf.create(running)
            _apply_overrides(partial, overrides)

            # Descendant provenance wins over downstream hints accumulated
            # from earlier stage snapshots.
            directory = _directory_from(spec, context_config, overrides)
            if directory is None:
                directory = _directory_from(spec, partial, overrides)
            if directory is None:
                continue

            path = _snapshot_path(directory, spec.snapshot_stem or spec.name)
            if not path.is_file() or loaded_paths.get(spec.name) == path:
                continue

            loaded[spec.name], loaded_keys[spec.name] = _load_snapshot(path, spec.name)
            loaded_paths[spec.name] = path
            discovered = True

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

                # A later stage is a more specific provenance source for its
                # ancestors. Earlier snapshots cannot overwrite it.
                if spec_index < context_source_index.get(key, -1):
                    continue
                OmegaConf.update(context_config, key, value, merge=False)
                context_source_index[key] = spec_index

        if not discovered:
            break

    return loaded, loaded_paths, loaded_keys


def _validate_parent_links(
    specs: tuple,
    loaded: Mapping[str, DictConfig],
    loaded_paths: Mapping[str, Path],
    overrides: Mapping[str, str],
) -> None:
    """Validate saved ancestor links and explicit ancestor overrides."""
    spec_index = {spec.name: index for index, spec in enumerate(specs)}
    directory_owner = {spec.log_dir: spec for spec in specs if spec.log_dir is not None}

    for stage, snapshot in loaded.items():
        child_index = spec_index[stage]

        for key, parent_spec in directory_owner.items():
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

        own_spec = specs[child_index]
        for key, value in overrides.items():
            parent_spec = directory_owner.get(key)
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


def _changed_keys(
    saved: DictConfig, supplied: DictConfig, overrides: Mapping[str, str]
) -> list[str]:
    """Return the top-level keys whose supplied value differs from the saved one.

    The saved config is already resolved, so the supplied config is resolved on
    top of it before the comparison. Values set on the command line are equal
    on both sides.
    """
    merged = OmegaConf.to_container(saved, resolve=False)
    _merge_top_level(merged, OmegaConf.to_container(supplied, resolve=False))
    current = OmegaConf.create(merged)
    _apply_overrides(current, overrides)
    try:
        OmegaConf.resolve(current)
    except OmegaConfBaseException:
        # The saved config is the one in use, so the supplied one may be partial.
        return []
    before = normalize_paths(OmegaConf.to_container(saved))
    after = normalize_paths(OmegaConf.to_container(current))
    return sorted(key for key in supplied if before.get(key) != after.get(key))


def _warn_saved_predecessor_differences(
    specs: tuple,
    requested: set[str],
    own: Mapping[str, Optional[DictConfig]],
    loaded: Mapping[str, DictConfig],
    loaded_paths: Mapping[str, Path],
    overrides: Mapping[str, str],
) -> None:
    """Warn when an unrequested predecessor differs from its supplied config.

    Later stages inherit only from the last stage of each role, so the other
    stages of that role are not compared.
    """
    last_by_role = {resolve_config_roles(spec.config): spec for spec in specs}
    requested_roles = {
        resolve_config_roles(spec.config) for spec in specs if spec.name in requested
    }
    for role, spec in last_by_role.items():
        if role in requested_roles:
            continue
        if spec.name not in loaded or own[spec.name] is None:
            continue
        differences = _changed_keys(loaded[spec.name], own[spec.name], overrides)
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


def normalize_paths(value, *, specifier: bool = False):
    """Rewrite every string as an absolute path so equal paths compare equal.

    Strings that are not paths stay distinct because all of them are rewritten
    in the same way.

    Args:
        value: Setting value, which can be a nested list or dict.
        specifier: Whether the strings are SpeechLM data specifiers such as
            ``task:name:path``. Each field is then rewritten on its own.

    Returns:
        The value with rewritten strings.

    Example:
        >>> normalize_paths("data/") == normalize_paths("./data")
        True
    """
    if isinstance(value, dict):
        return {k: normalize_paths(v, specifier=specifier) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize_paths(item, specifier=specifier) for item in value]
    if not isinstance(value, str) or not value:
        return value
    if specifier:
        return [os.path.realpath(part) for part in value.split(":")]
    return os.path.realpath(value)


def _stats_settings(config: DictConfig) -> dict:
    """Return the settings that determine the collected statistics.

    Args:
        config: Resolved training config.

    Returns:
        Comparable values by setting name. Settings read from the native
        SpeechLM file are named ``speechlm_config:<key>``.

    Example:
        >>> _stats_settings(OmegaConf.create({"fs": 16000}))["fs"]
        16000
    """
    settings = {}
    for key in _STATS_KEYS:
        value = OmegaConf.select(config, key)
        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=False)
        settings[key] = normalize_paths(value, specifier=key.endswith("_specifier"))

    native_path = OmegaConf.select(config, "speechlm_config")
    if native_path and Path(native_path).is_file():
        native = OmegaConf.load(native_path)
        for io_config in (native.get("multimodal_io") or {}).values():
            for key in _SPEECHLM_IGNORED_IO_KEYS:
                if io_config is not None:
                    io_config.pop(key, None)
        for key in _SPEECHLM_STATS_KEYS:
            value = OmegaConf.select(native, key)
            if OmegaConf.is_config(value):
                value = OmegaConf.to_container(value, resolve=False)
            settings[f"speechlm_config:{key}"] = normalize_paths(value)
    return settings


def _warn_shared_stats_differences(
    requested: set[str],
    stage_configs: Mapping[str, DictConfig],
    loaded: Mapping[str, DictConfig],
    loaded_paths: Mapping[str, Path],
) -> None:
    """Warn when train reuses statistics collected with other data settings.

    Args:
        requested: Names of the stages in this run.
        stage_configs: Resolved config of each stage in this run.
        loaded: Saved config of each stage found on disk.
        loaded_paths: Path of each saved config.

    Example:
        >>> saved = OmegaConf.create({"data_dir": "data"})
        >>> _warn_shared_stats_differences(
        ...     {"train"},
        ...     {"train": OmegaConf.create({"data_dir": "./data"})},
        ...     {"collect_stats": saved},
        ...     {"collect_stats": Path("exp/stats/collect_stats.yaml")},
        ... )  # logs nothing because both paths are the same directory
    """
    if "train" not in requested or "collect_stats" in requested:
        return
    if "collect_stats" not in loaded:
        return

    saved = _stats_settings(loaded["collect_stats"])
    current = _stats_settings(stage_configs["train"])
    differences = [
        key for key in {**saved, **current} if saved.get(key) != current.get(key)
    ]
    if differences:
        logger.warning(
            "train reuses the statistics described by %s, but these settings "
            "differ from the ones used to collect them: %s. If the change "
            "affects the features or lengths, run collect_stats and train with "
            "a separate --stats-dir.",
            loaded_paths["collect_stats"],
            ", ".join(differences),
        )


def _build_resolved_stage_configs(
    system_cls: type,
    specs: tuple,
    requested: set[str],
    own: Mapping[str, Optional[DictConfig]],
    loaded: Mapping[str, DictConfig],
    loaded_keys: Mapping[str, tuple[str, ...] | None],
    overrides: Mapping[str, str],
) -> Tuple[Dict[str, DictConfig], Dict[str, tuple[str, ...] | None], set[str]]:
    """Build one resolved config per stage from selected snapshot/config inputs."""
    selected = {}
    for spec in specs:
        if spec.name not in requested and spec.name in loaded:
            contribution = loaded[spec.name]
        elif own[spec.name] is not None:
            contribution = own[spec.name]
        else:
            contribution = loaded.get(spec.name)
        selected[spec.name] = contribution

    directory_help = build_stage_flag_parser(system_cls.stages).format_help()
    stage_configs: Dict[str, DictConfig] = {}
    own_keys: Dict[str, tuple[str, ...] | None] = {}
    available = set()

    for index, spec in enumerate(specs):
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

            # Same-role predecessors contribute only their directory identity
            # when this stage has a fresh config, preventing stale model keys
            # from leaking between training variants.
            if has_own_config and role_key == current_role_key:
                if contribution is not None and previous_spec.log_dir:
                    value = OmegaConf.select(contribution, previous_spec.log_dir)
                    if value is not None:
                        _set_dotted(running, previous_spec.log_dir, value)
                continue

            if latest_for_roles.get(role_key) != previous_index:
                continue
            if contribution is not None:
                if contribution is not loaded.get(previous_spec.name):
                    # Keep resolved values from this role before the next
                    # stage can override the keys they interpolated from.
                    contribution = OmegaConf.masked_copy(
                        stage_configs[previous_spec.name],
                        list(own_keys[previous_spec.name] or ()),
                    )
                _merge_top_level(
                    running, OmegaConf.to_container(contribution, resolve=False)
                )

        contribution = selected[spec.name]
        if contribution is not None:
            payload = OmegaConf.to_container(contribution, resolve=False)
            if contribution is loaded.get(spec.name):
                keys = loaded_keys[spec.name]
                if keys is None and has_own_config:
                    declared = OmegaConf.to_container(own[spec.name], resolve=False)
                    keys = tuple(
                        key
                        for key, value in declared.items()
                        if key in payload
                        and (value is not None or payload[key] is None)
                    )
                own_keys[spec.name] = keys
            else:
                own_keys[spec.name] = tuple(
                    key
                    for key, value in payload.items()
                    if value is not None or running.get(key) is None
                )
            _merge_top_level(running, payload)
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


def resolve_stage_configs(
    system_cls: type,
    requested_stages: Iterable[str],
    configs_by_role: Mapping[str, Optional[DictConfig]],
    cli_dir_overrides: Mapping[str, "str | Path"],
) -> Tuple[Dict[str, DictConfig], Dict[str, tuple[str, ...] | None], set[str]]:
    """Resolve configs by following the filesystem tree of stage directories."""
    requested = set(requested_stages)
    specs = _in_scope_specs(system_cls, requested)
    if not specs:
        return {}, {}, set()

    overrides = {
        key: str(value) for key, value in cli_dir_overrides.items() if value is not None
    }
    own = {spec.name: _own_config_for(spec, configs_by_role) for spec in specs}

    loaded, loaded_paths, loaded_keys = _discover_snapshots(specs, own, overrides)
    _validate_parent_links(specs, loaded, loaded_paths, overrides)
    _warn_saved_predecessor_differences(
        specs, requested, own, loaded, loaded_paths, overrides
    )
    stage_configs, own_keys, available = _build_resolved_stage_configs(
        system_cls, specs, requested, own, loaded, loaded_keys, overrides
    )
    _warn_shared_stats_differences(requested, stage_configs, loaded, loaded_paths)
    return stage_configs, own_keys, available


def snapshot_config(
    log_dir,
    stage,
    resolved,
    *,
    own_keys: tuple[str, ...] | None = None,
    snapshot_stem: str | None = None,
    dry_run: bool = False,
    is_rank0: bool = True,
) -> Optional[Path]:
    """Persist the full resolved config in the stage-instance directory."""
    if dry_run or not is_rank0 or not log_dir:
        return None

    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = snapshot_stem or stage
    path = _snapshot_path(directory, stem)
    new_text = OmegaConf.to_yaml(resolved, resolve=True)
    if own_keys is not None:
        # Commit the keys atomically with the YAML while keeping the file a
        # plain resolved config for OmegaConf callers and stage retries.
        new_text = f"{_OWN_KEYS_HEADER}{json.dumps(own_keys)}\n{new_text}"

    if path.exists():
        old_text = path.read_text(encoding="utf-8")
        if old_text == new_text:
            return path
        history = directory / ".config_history"
        history.mkdir(parents=True, exist_ok=True)
        previous = history / f"{stem}.{int(time.time())}.yaml"
        shutil.copy2(path, previous)
        logger.info("%s config changed; previous snapshot kept at %s", stage, previous)

    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(new_text, encoding="utf-8")
    os.replace(tmp, path)
    return path


__all__ = ["normalize_paths", "resolve_stage_configs", "snapshot_config"]
