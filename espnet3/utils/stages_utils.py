"""Helpers for selecting and running stage methods on system objects."""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import time
from pathlib import Path
from typing import Any, Iterable, List, Sequence

from omegaconf import OmegaConf

from espnet3.contract.stages import resolve_config_roles, stage_log_dir, stage_spec
from espnet3.utils.logging_utils import (
    log_stage,
    log_stage_metadata,
    set_stage_log_handler,
)
from espnet3.utils.stage_configs import snapshot_config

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


def _bind_resolved_stage_config(system: Any, stage: str, config: Any) -> None:
    """Bind the current stage's resolved config to its legacy role aliases."""
    if config is None:
        return
    spec = stage_spec(type(system), stage)
    for role in resolve_config_roles(spec.config):
        setattr(system, f"{role}_config", config)


def _get_stage_log_mode(system: Any) -> str:
    """Return normalized stage_log_mode from training_config, defaulting to rank0."""
    mode = "rank0"
    training_config = getattr(system, "training_config", None)
    if training_config is not None:
        mode = getattr(training_config, "stage_log_mode", mode)
    return str(mode).lower()


def _is_explicit_training_resume(stage: str, config: Any) -> bool:
    """Return True only when checkpoint resume is explicit."""
    if stage != "train" or config is None:
        return False
    fit = config.get("fit") if hasattr(config, "get") else getattr(config, "fit", None)
    if not fit:
        return False
    ckpt_path = (
        fit.get("ckpt_path") if hasattr(fit, "get") else getattr(fit, "ckpt_path", None)
    )
    return bool(ckpt_path)


def _is_explicit_upload_update(stage: str, config: Any) -> bool:
    """Return True only for an explicitly requested Hugging Face repo update."""
    if stage != "upload_model" or config is None:
        return False
    upload = (
        config.get("upload_model")
        if hasattr(config, "get")
        else getattr(config, "upload_model", None)
    )
    if not upload:
        return False
    update = upload.get("update", False) if hasattr(upload, "get") else False
    return bool(update)


def _same_saved_config(snapshot: Path, config: Any) -> bool:
    """Return whether an incomplete node is being retried unchanged."""
    if config is None:
        return False
    try:
        saved = OmegaConf.load(snapshot)
        return OmegaConf.to_container(saved, resolve=True) == OmegaConf.to_container(
            config, resolve=True
        )
    except Exception:
        return False


def _guard_existing_stage_node(
    *,
    stage: str,
    log_dir: Path | None,
    config: Any,
    rank: int,
) -> None:
    """Protect completed experiment nodes from any overwrite.

    A completed node is immutable. An incomplete node may be retried only with
    the same resolved config, except training may explicitly add fit.ckpt_path
    to resume from a checkpoint.
    """
    if log_dir is None:
        return

    directory = Path(log_dir)
    snapshot = directory / f"{stage}.yaml"
    completed = directory / f"{stage}.done"

    # Completion markers are written only after a successful stage, so every
    # rank can safely reject a completed node. This prevents rank 0 from
    # failing while other ranks enter DDP and hang at rendezvous.
    if completed.exists() and _is_explicit_upload_update(stage, config):
        logger.info(
            "Re-running upload_model at %s because upload_model.update is true",
            directory,
        )
        return

    if completed.exists():
        raise RuntimeError(
            f"Refusing to modify completed stage node: {directory}. "
            f"If this stage was incorrectly marked complete and you really need "
            f"to retry it, carefully remove only the completion marker first:\n"
            f"  rm -- {shlex.quote(str(completed))}\n"
            f"If this completed node is only a prerequisite for later stages, "
            f"leave it untouched and remove {stage!r} from --stages; run only "
            f"the downstream stage(s). Then rerun with the same resolved config. "
            f"Do not remove the marker just to change the experiment configuration; "
            f"create a new branch/directory for a different experiment. Existing "
            f"artifacts in this directory may be replaced by the retry, so verify "
            f"the path before removing the marker."
        )

    # Rank 0 owns snapshot creation. On a first distributed run, non-zero
    # ranks may observe the snapshot written moments earlier by rank 0; that
    # must not be mistaken for a pre-existing incomplete experiment.
    if rank != 0:
        return

    if not snapshot.exists():
        return

    if _same_saved_config(snapshot, config):
        logger.info("Retrying incomplete %s stage node at %s", stage, directory)
        return

    if _is_explicit_training_resume(stage, config):
        logger.info(
            "Resuming incomplete training node at %s because fit.ckpt_path is set",
            directory,
        )
        return

    raise RuntimeError(
        "Refusing to reuse incomplete stage node with a different config: "
        f"{directory}. Create a new branch/directory. Training continuation "
        "is allowed only with an explicit fit.ckpt_path."
    )


def _mark_stage_complete(stage: str, log_dir: Path | None, rank: int) -> None:
    """Atomically mark a stage node complete after successful execution."""
    if rank != 0 or log_dir is None:
        return
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{stage}.done"
    tmp = directory / f".{stage}.done.tmp"
    tmp.write_text(f"{time.time()}\n", encoding="utf-8")
    os.replace(tmp, target)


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
            _bind_resolved_stage_config(system, stage, config)

            _guard_existing_stage_node(
                stage=stage,
                log_dir=Path(log_dir) if log_dir else None,
                config=config,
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
                _mark_stage_complete(
                    stage,
                    Path(log_dir) if log_dir else None,
                    rank,
                )
                elapsed = time.perf_counter() - start
                log.info("=== [DONE] stage: %s (%.2fs) ===", stage, elapsed)
