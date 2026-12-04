"""Generic entry point for directory-tree ESPnet3 experiments."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Sequence

from espnet3.contract.stages import generate_stage_flag_mapping, roles, stage_names
from espnet3.utils.config_utils import load_and_merge_config
from espnet3.utils.logging_utils import configure_logging
from espnet3.utils.run_utils import ConfigError
from espnet3.utils.stage_configs import resolve_stage_configs
from espnet3.utils.stage_cli import add_stage_flags
from espnet3.utils.stages_utils import resolve_stages, run_stages


def build_parser(system_cls: type) -> argparse.ArgumentParser:
    """Build config-role and stage-instance directory CLI options."""
    names = stage_names(system_cls)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stages",
        choices=names + ["all"],
        nargs="+",
        default=names,
        help="Which stages to run. Multiple values allowed.",
    )
    for role in roles(system_cls):
        parser.add_argument(
            f"--{role}_config",
            default=None,
            type=Path,
            help=f"Hydra config for the {role} role's stages.",
        )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print what would be executed without actually running stages.",
    )
    parser.add_argument(
        "--write_requirements",
        action="store_true",
        help="Write requirements.txt alongside each stage log.",
    )
    parser.add_argument(
        "--allow_stage_overwrite",
        "--allow-stage-overwrite",
        action="store_true",
        help=(
            "Explicitly allow reusing an existing stage-instance directory. "
            "By default ESPnet3 refuses to run a stage when <stage>.yaml "
            "already exists there. Training resume is the exception when "
            "fit.ckpt_path is explicitly set."
        ),
    )
    return add_stage_flags(parser, system_cls.stages)


def default_conf_package(system_cls: type) -> str:
    """Return the TEMPLATE package that provides this system's defaults."""
    system_name = system_cls.__module__.split(".")[-2]
    return f"egs3.TEMPLATE.{system_name}"


def launch(
    system_cls: type,
    *,
    conf_package: str | None = None,
    argv: Sequence[str] | None = None,
    parser: argparse.ArgumentParser | None = None,
) -> None:
    """Resolve requested stage instances from configs and directory snapshots.

    A stage directory is both its output location and its provenance identity.
    An inference run is restored from inference_dir/infer.yaml and a metrics
    run from metrics_dir/measure.yaml. No separate experiment config registry
    is consulted.

    A role config is optional when the corresponding stage can be restored from
    a directory passed on the command line. This makes sibling branches such as
    multiple inference or metrics trials independently replayable.
    """
    parser = parser or build_parser(system_cls)
    args = parser.parse_args(argv)
    names = stage_names(system_cls)
    stages_to_run = resolve_stages(args.stages, names)
    system_roles = roles(system_cls)
    package = conf_package or default_conf_package(system_cls)

    configs = {}
    for role in system_roles:
        path = getattr(args, f"{role}_config")
        configs[role] = (
            load_and_merge_config(
                path,
                config_name=f"{role}.yaml",
                default_package=package,
                resolve=False,
            )
            if path is not None
            else None
        )

    cli_dir_overrides = {}
    for canonical_key in set(generate_stage_flag_mapping(system_cls.stages).values()):
        value = getattr(args, canonical_key.replace(".", "_"), None)
        if value is not None:
            cli_dir_overrides[canonical_key] = str(value)

    logger = configure_logging()
    stage_configs, own_keys, available = resolve_stage_configs(
        system_cls,
        stages_to_run,
        configs,
        cli_dir_overrides,
    )
    if not available:
        role_flags = ", ".join(f"--{role}_config" for role in system_roles)
        dir_flags = ", ".join(
            "--" + key.replace(".", "-").replace("_", "-")
            for key in sorted(
                set(generate_stage_flag_mapping(system_cls.stages).values())
            )
        )
        raise ConfigError(
            f"No supplied or saved config can resolve stages {stages_to_run}. "
            f"Provide a role config ({role_flags}) or a stage-instance directory "
            f"({dir_flags})."
        )

    constructor_args = {
        "configs": configs,
        "stages_to_run": stages_to_run,
        "resolved_configs": (stage_configs, own_keys),
    }
    parameters = inspect.signature(system_cls).parameters
    if "configs" not in parameters:
        constructor_args = {
            f"{role}_config": configs[role] for role in system_roles if configs[role]
        }

    system = system_cls(**constructor_args)
    system.stage_configs = stage_configs
    system.own_keys = own_keys

    logger.info("System: %s", system_cls.__name__)
    logger.info("Requested stages: %s", args.stages)
    logger.info("Resolved stages: %s", stages_to_run)

    run_stages(system=system, stages_to_run=stages_to_run, args=args, log=logger)
