"""Helpers for selecting and running stage methods on system objects."""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Any, Iterable, List, Sequence

from espnet3.contract.stages import stage_log_dir
from espnet3.utils.stage_configs import snapshot_config
from espnet3.utils.logging_utils import (
    log_stage,
    log_stage_metadata,
    set_stage_log_handler,
)

logger = logging.getLogger(__name__)

_RANK_ENV_KEYS = (
    "RANK",
    "LOCAL_RANK",
    "SLURM_PROCID",
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "MPI_RANK",
)


def _get_process_rank() -> int:
    """Return current process rank from torch.distributed or env vars."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:
        pass

    for key in _RANK_ENV_KEYS:
        value = os.environ.get(key)
        if value is not None and value.isdigit():
            return int(value)
    return 0


def _get_stage_log_mode(system: Any) -> str:
    """Return normalized stage_log_mode from training_config, defaulting to rank0."""
    mode = "rank0"
    training_config = getattr(system, "training_config", None)
    if training_config is not None:
        mode = getattr(training_config, "stage_log_mode", mode)
    return str(mode).lower()


def _is_explicit_training_resume(stage: str, config: Any) -> bool:
    """Return True only when the user explicitly requested checkpoint resume."""
    if stage != "train" or config is None:
        return False
    try:
        fit = config.get("fit")
    except AttributeError:
        fit = getattr(config, "fit", None)
    if not fit:
        return False
    try:
        ckpt_path = fit.get("ckpt_path")
    except AttributeError:
        ckpt_path = getattr(fit, "ckpt_path", None)
    return bool(ckpt_path)


def _guard_existing_stage_node(
    *,
    stage: str,
    log_dir: Path | None,
    config: Any,
    args: argparse.Namespace | None,
    rank: int,
) -> None:
    """Refuse accidental reuse of an existing stage-instance directory."""
    if rank != 0 or log_dir is None:
        return

    marker = Path(log_dir) / f"{stage}.yaml"
    if not marker.exists():
        return

    if bool(getattr(args, "allow_stage_overwrite", False) if args else False):
        logger.warning(
            "Explicitly overwriting existing %s stage node at %s",
            stage,
            log_dir,
        )
        return

    if _is_explicit_training_resume(stage, config):
        logger.info(
            "Reusing existing training node at %s because fit.ckpt_path is set",
            log_dir,
        )
        return

    raise RuntimeError(
        f"Refusing to overwrite existing stage node: {marker}. "
        "Choose a new stage directory/config name. If overwriting is really "
        "intended, pass --allow-stage-overwrite. For training continuation, "
        "set fit.ckpt_path explicitly so the run is treated as a resume."
    )


def resolve_stages(
    requested: Sequence[str],
    stages: Sequence[str],
) -> List[str]:
    """Resolve a requested stage list against the available stages.

    The special token ``"all"`` expands to all known stages in order.
    Otherwise, the returned list preserves the order of ``stages`` and
    includes only those present in ``requested``.
    """
    if "all" in requested:
        return list(stages)
    requested_set = set(requested)
    return [s for s in stages if s in requested_set]


def run_stages(
    system: Any,
    stages_to_run: Iterable[str],
    args: argparse.Namespace | None = None,
    log: logging.Logger | None = None,
) -> None:
    """Invoke stage methods on ``system`` in order with logging and timing.

    Args:
        system: Object providing stage methods named in ``stages_to_run``.
        stages_to_run: Iterable of stage method names to execute.
        args: Parsed CLI arguments. ``dry_run`` and ``write_requirements`` are
            read from here when present.
        log: Optional logger instance; defaults to module logger.

    Raises:
        AttributeError: If a named stage method is missing on ``system``.
        TypeError: If a stage method rejects CLI-provided arguments.
        Exception: Re-raises any exception from a stage method.

    Examples:
        >>> from espnet3.contract.stages import StageSpec
        >>> class ExampleSystem:
        ...     stages = (StageSpec(name="train", config="training"),)
        ...     _default_log_dir = None
        ...     def train(self):
        ...         print("training ran")
        >>> run_stages(ExampleSystem(), ["train"])
        training ran
    """
    log = log or logger
    dry_run = bool(getattr(args, "dry_run", False))
    for stage in stages_to_run:
        fn = getattr(system, stage, None)
        if fn is None:
            raise AttributeError(f"System has no stage method: {stage}")

        with log_stage(stage):
            if dry_run:
                log.info("[DRY RUN] would run stage: %s", stage)
                continue

            log_dir = stage_log_dir(system, stage)
            rank = _get_process_rank()
            config = getattr(system, "stage_configs", {}).get(stage)

            _guard_existing_stage_node(
                stage=stage,
                log_dir=Path(log_dir) if log_dir else None,
                config=config,
                args=args,
                rank=rank,
            )

            # The full resolved config lives in the same directory as this
            # concrete stage instance. This directory is the provenance node;
            # there is intentionally no separate exp_dir/config registry.
            if config is not None:
                snapshot_config(
                    log_dir=log_dir,
                    stage=stage,
                    resolved=config,
                    is_rank0=(rank == 0),
                )

            # stage_log_mode controls per-rank logging: "rank0" or "per_rank".
            # rank0 avoids multi-process rotation races;
            # per_rank writes per-rank logs.
            #
            # This applies to every stage, not just `train`: one `srun python
            # run.py --stages create_dataset train` launches all ranks through
            # the earlier stages too, and unguarded rotation there made every
            # rank but the winner of the `os.replace` race die with
            # FileNotFoundError.
            stage_log_mode = _get_stage_log_mode(system)
            if stage_log_mode not in {"rank0", "per_rank"}:
                log.error(
                    "Unknown stage_log_mode=%r (expected 'rank0' or 'per_rank'); "
                    "falling back to 'rank0'.",
                    stage_log_mode,
                )
                stage_log_mode = "rank0"
            if stage_log_mode == "rank0" and rank != 0:
                # Non-zero ranks skip file logging in rank0 mode.
                log_dir = None

            filename = (
                f"{stage}.log"
                if stage_log_mode == "rank0"
                else f"{stage}_rank{rank}.log"
            )

            set_stage_log_handler(
                Path(log_dir) if log_dir else None,
                filename=filename,
            )
            log_stage_metadata(log, system=system, args=args)

            start = time.perf_counter()
            log.info("=== [START] stage: %s ===", stage)
            try:
                # Stages are invoked with no CLI args; any TypeError here is an
                # internal failure (e.g. stats collation), not a bad-arguments
                # error from the stage signature.
                fn()
            except Exception:
                elapsed = time.perf_counter() - start
                log.exception("Stage '%s' failed after %.2fs", stage, elapsed)
                raise
            else:
                elapsed = time.perf_counter() - start
                log.info("=== [DONE] stage: %s (%.2fs) ===", stage, elapsed)
