"""CLI helpers for directory-valued StageSpec.log_dir fields."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from espnet3.contract.stages import generate_stage_flag_mapping

if TYPE_CHECKING:
    from espnet3.contract.stages import StageSpec


def add_stage_flags(
    parser: argparse.ArgumentParser,
    system_stages: tuple["StageSpec", ...],
) -> argparse.ArgumentParser:
    """Add one CLI directory option for every declared stage log directory."""
    for flag_name, canonical_key in generate_stage_flag_mapping(system_stages).items():
        parser.add_argument(
            *dict.fromkeys([f"--{flag_name.replace('_', '-')}", f"--{flag_name}"]),
            dest=flag_name,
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
) -> argparse.ArgumentParser:
    """Return a parser containing the stage-directory options."""
    parser = argparse.ArgumentParser(
        description="Configure stage-instance directories."
    )
    return add_stage_flags(parser, system_stages)


__all__ = ["add_stage_flags", "build_stage_flag_parser"]
