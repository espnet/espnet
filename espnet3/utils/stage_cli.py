"""CLI utilities for wiring stage log_dir flags from StageSpec.

Builds argparse parsers whose arguments map to config keys via
`generate_stage_flag_mapping` from espnet3.contract.stages.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from espnet3.contract.stages import generate_stage_flag_mapping

if TYPE_CHECKING:
    from espnet3.contract.stages import StageSpec


# Normalize a config key or OmegaConf dotted path into a safe argparse destination.
# e.g., "tokenizer.save_path" -> "tokenizer_save_path"
#        "exp_dir" -> "exp_dir"
def _sanitize_dest_key(key: str) -> str:
    return key.replace(".", "_")


def add_stage_flags(
    parser: argparse.ArgumentParser,
    system_stages: tuple[StageSpec, ...],
    *,
    prefix: str = "",
) -> argparse.ArgumentParser:
    """Add CLI flags for all stage log_dir targets to an argparse parser.

    Transforms the output of `generate_stage_flag_mapping` into argparse
    arguments. When multiple flag names (e.g., canonical + aliases) map to
    the same canonical location, they all write their values to the SINGLE
    argparse destination corresponding to the canonical key, ensuring a
    single canonical value is captured on parse.

    Args:
        parser: The argparse parser to extend. If None, a new one is created.
        system_stages: The system's declared stages tuple.
        prefix: Prefix to prepend to all CLI flag names (e.g., "stats" for
            --stats-exp-dir-style flags). Useful when a single parser holds
            more than one "direction" of stages within the same command.
            The prefix is NOT applied to the argparse destination.

    Returns:
        The parser with new flags added.

    Examples:
        >>> import argparse
        >>> from espnet3.contract.stages import StageSpec
        >>> spec = StageSpec(name="train", config="training", log_dir="exp_dir")
        >>> parser = argparse.ArgumentParser()
        >>> parser = add_stage_flags(parser, (spec,))
        >>> parser.parse_args(["--exp-dir", "/tmp/exp"]).exp_dir
        '/tmp/exp'
        >>> parser.parse_args(["--exp_dir", "/tmp/exp"]).exp_dir
        '/tmp/exp'
    """
    if parser is None:
        parser = argparse.ArgumentParser()

    flag_mapping = generate_stage_flag_mapping(system_stages)

    if not flag_mapping:
        # No stage log directories declared; nothing to add.
        return parser

    for flag_name, canonical_config_key in flag_mapping.items():
        # Build CLI flag name with prefix
        effective_flag = flag_name
        if prefix:
            effective_flag = f"{prefix}_{flag_name}"

        flag_name_dashed = effective_flag.replace("_", "-")

        # Use the canonical config key as a safe argparse destination.
        dest_key = _sanitize_dest_key(canonical_config_key)

        help_text = f"Output directory for stage. Config key: `{canonical_config_key}`."

        # A config key is snake_case, so its flag has two natural spellings.
        # Both are accepted and write to the same destination: the docs and
        # recipe READMEs use the underscore form the config key itself has,
        # while the dashed form is the usual CLI convention.
        option_strings = [f"--{flag_name_dashed}"]
        if effective_flag != flag_name_dashed:
            option_strings.append(f"--{effective_flag}")
        # A caller may have registered a spelling already (launch() adds
        # --exp_dir itself, for systems whose stages declare no exp_dir
        # log_dir). Adding it again is an argparse error, so keep theirs.
        option_strings = [
            option
            for option in option_strings
            if option not in parser._option_string_actions
        ]
        if not option_strings:
            continue

        parser.add_argument(
            *option_strings,
            dest=dest_key,
            type=str,
            default=None,
            help=help_text,
            metavar="DIR",
        )

    return parser


def build_stage_flag_parser(
    system_stages: tuple[StageSpec, ...],
    *,
    prefix: str = "",
) -> argparse.ArgumentParser:
    """Build a new parser with all stage log_dir flags.

    Args:
        system_stages: The system's declared stages.
        prefix: Optional prefix for flags as in :func:`add_stage_flags`.

    Returns:
        A new ArgumentParser ready to handle stage log_dir CLI arguments.

    Example:
        >>> from espnet3.contract.stages import StageSpec
        >>> spec = StageSpec(name="train", config="training", log_dir="exp_dir")
        >>> parser = build_stage_flag_parser((spec,))
        >>> parser.print_help()  # Shows --exp-dir flag
    """
    parser = argparse.ArgumentParser(
        description="Configure stage-specific directory paths."
    )
    return add_stage_flags(parser, system_stages, prefix=prefix)


__all__ = [
    "add_stage_flags",
    "build_stage_flag_parser",
]
