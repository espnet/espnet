"""CLI helpers for directory-valued StageSpec.log_dir fields."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from espnet3.contract.stages import generate_stage_flag_mapping

if TYPE_CHECKING:
    from espnet3.contract.stages import StageSpec


def _sanitize_dest_key(key: str) -> str:
    """Map an OmegaConf dotted key to an argparse destination."""
    return key.replace(".", "_")


def add_stage_flags(
    parser: argparse.ArgumentParser,
    system_stages: tuple["StageSpec", ...],
    *,
    prefix: str = "",
) -> argparse.ArgumentParser:
    """Add one CLI directory option for every declared stage log directory."""
    for flag_name, canonical_key in generate_stage_flag_mapping(system_stages).items():
        effective = f"{prefix}_{flag_name}" if prefix else flag_name
        dashed = f"--{effective.replace('_', '-')}"
        underscored = f"--{effective.replace('.', '_')}"
        option_strings = [dashed]
        if underscored != dashed:
            option_strings.append(underscored)
        parser.add_argument(
            *option_strings,
            dest=_sanitize_dest_key(canonical_key),
            type=str,
            default=None,
            help=(
                "Directory identifying the stage instance. "
                f"Config key: {canonical_key}."
            ),
            metavar="DIR",
        )
    return parser


def build_stage_flag_parser(
    system_stages: tuple["StageSpec", ...],
    *,
    prefix: str = "",
) -> argparse.ArgumentParser:
    """Return a parser containing the stage-directory options."""
    parser = argparse.ArgumentParser(
        description="Configure stage-instance directories."
    )
    return add_stage_flags(parser, system_stages, prefix=prefix)


__all__ = ["add_stage_flags", "build_stage_flag_parser"]
