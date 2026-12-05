#!/usr/bin/env python3
# Copyright 2025 Jinchuan Tian (Carnegie Mellon University)
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Training script for SpeechLM with distributed training support."""

import argparse
import logging
import os
import random
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import wandb
import yaml

from espnet3.systems.speechlm.src.dataloader.iterator import DataIteratorFactory
from espnet3.systems.speechlm.src.model import _all_job_types
from espnet3.systems.speechlm.src.utils.checkpoint import latest_checkpoint


def get_parser() -> argparse.ArgumentParser:
    """Build argument parser for training script."""
    parser = argparse.ArgumentParser(
        description="SpeechLM Distributed Training Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Distributed training
    dist_group = parser.add_argument_group("Distributed Training")
    dist_group.add_argument(
        "--local_rank",
        type=int,
        default=None,
        help="Local rank for distributed training (set by launcher)",
    )

    # Training configuration
    train_group = parser.add_argument_group("Training Configuration")
    train_group.add_argument(
        "--train-config",
        type=Path,
        required=True,
        help="Path to training configuration file",
    )
    train_group.add_argument(
        "--output-dir",
        type=Path,
        default=Path("exp/train"),
        help="Directory to save checkpoints and logs",
    )
    train_group.add_argument(
        "--resume-path",
        type=Path,
        default=None,
        help="Path to checkpoint to resume training from",
    )

    # Data configuration
    data_group = parser.add_argument_group("Data Configuration")
    data_group.add_argument(
        "--train-unregistered-specifier",
        type=str,
        action="append",
        default=[],
        required=False,
        help="One unregistered train specifier; repeat for additional datasets. "
        "Format: 'task:name:data_json[:factor]' "
        "(e.g., 'asr:librispeech:train.json:2.0')",
    )
    data_group.add_argument(
        "--train-registered-specifier",
        type=str,
        action="append",
        default=[],
        required=False,
        help="One registered train specifier; repeat for additional datasets. "
        "Format: 'task:name[:factor]' "
        "(e.g., 'tts:ljspeech:1.5')",
    )
    data_group.add_argument(
        "--valid-unregistered-specifier",
        type=str,
        action="append",
        default=[],
        required=False,
        help="One unregistered validation specifier; repeat for more datasets. "
        "Format: 'task:name:data_json[:factor]' "
        "(e.g., 'asr:librispeech:valid.json')",
    )
    data_group.add_argument(
        "--valid-registered-specifier",
        type=str,
        action="append",
        default=[],
        required=False,
        help="One registered validation specifier; repeat for more datasets. "
        "Format: 'task:name[:factor]' "
        "(e.g., 'tts:ljspeech:1.0')",
    )
    data_group.add_argument(
        "--stats-dir",
        type=Path,
        required=True,
        help="The folder of length statistics",
    )
    data_group.add_argument(
        "--save-loader-state",
        action="store_true",
        default=False,
        help="Whether to save the loader state for resuming training",
    )

    # Logging configuration
    log_group = parser.add_argument_group("Logging")
    log_group.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level",
    )

    # Wandb configuration
    wandb_group = parser.add_argument_group("Weights & Biases Configuration")
    wandb_group.add_argument(
        "--wandb-mode",
        type=str,
        default="online",
        choices=["online", "offline", "disabled"],
        help="Wandb logging mode (online=sync to cloud, offline=local only)",
    )
    wandb_group.add_argument(
        "--wandb-project",
        type=str,
        default="speechlm",
        help="Project name for wandb",
    )
    wandb_group.add_argument(
        "--wandb-name",
        type=str,
        default=None,
        help="Run name for wandb (defaults to output dir name)",
    )
    wandb_group.add_argument(
        "--wandb-tags",
        type=str,
        nargs="+",
        default=None,
        help="Tags for organizing runs (e.g., baseline, v2, ablation)",
    )

    return parser


def set_seed(seed: int):
    """Set random seed for all RNGs to ensure reproducibility across ranks."""
    # TODO(Jinchuan): When adding PP or TP support, also seed:
    #  1. DTensor RNG: torch.distributed.tensor._random.manual_seed(seed, world_mesh)
    #     — needed for DTensor ops (e.g. dropout) after FSDP2 wrapping.
    #  2. PP-distinct seeds: offset seed by PP rank so different pipeline stages
    #     get different weight init. See torchtitan's set_determinism() for reference.
    #  Both require parallel_dims/world_mesh, only available after init_parallel_dims().
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def record_token_layout(config_path: Path, intervals: dict) -> None:
    """Write this run's token layout into the saved config.

    Token ids follow the order of `multimodal_io`, so a config re-saved with
    its keys sorted gives a different layout while the checkpoint still loads:
    the model decodes nothing recognisable and nothing says why. Recording the
    layout lets the job template catch that on load.

    `sort_keys=False` is the point of this function as much as the record is:
    dumping with the default would itself sort `multimodal_io` and move every
    id, which is the failure this guard exists to catch. Re-dumping does lose
    the comments and the formatting of the copy, which is why it rewrites the
    copy in the output directory and never the config the user passed in.

    A run that resumes finds the record already there and leaves it alone, so
    the layout of the first run is the one that is checked.
    """
    saved = yaml.safe_load(config_path.read_text()) or {}
    if "vocab_intervals" in saved:
        return
    saved["vocab_intervals"] = {
        name: [[int(start), int(end)] for start, end in pairs]
        for name, pairs in intervals.items()
    }
    config_path.write_text(yaml.safe_dump(saved, sort_keys=False, allow_unicode=True))


def main():
    parser = get_parser()
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load config early to determine trainer type
    with open(args.train_config, "r") as f:
        train_config = yaml.safe_load(f)

    trainer_config = train_config.get("trainer", {})
    trainer_type = trainer_config.get("type", "deepspeed")
    single_stage_titan = (
        trainer_type == "titan"
        and trainer_config.get("titan_config", {}).get("pp_degree", 1) == 1
    )
    if trainer_config.get("lora") is not None and not single_stage_titan:
        raise ValueError("SpeechLM LoRA requires the Titan trainer with pp_degree=1")

    # (1) Setup distributed training first to get rank info
    # Get local_rank from environment variable (set by torchrun) if not provided via CLI
    if args.local_rank is None:
        args.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(args.local_rank)

    # Initialize distributed - different approach for each trainer type
    if trainer_type == "deepspeed":
        import deepspeed

        deepspeed.init_distributed()
    else:
        # For TorchTitan, use standard PyTorch distributed init
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl")

    assert torch.distributed.is_initialized()
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    # (1.5) Global seed management — must run before model init so all ranks
    # initialize identical weights (required for FSDP2 HSDP correctness).
    seed = train_config.get("seed", 42)
    seed_tensor = torch.tensor([seed], dtype=torch.long, device="cuda")
    torch.distributed.broadcast(seed_tensor, src=0)
    seed = int(seed_tensor.item())
    set_seed(seed)

    # (2) Setup logging with rank-aware configuration
    log_format = (
        f"[Rank {rank}/{world_size}] "
        "%(asctime)s (%(module)s:%(lineno)d) "
        "%(levelname)s: %(message)s"
    )

    if args.local_rank == 0:
        log_level = args.log_level
    else:
        log_level = "CRITICAL"

    logging.basicConfig(
        level=log_level,
        format=log_format,
        stream=sys.stdout,
    )
    logger = logging.getLogger(__name__)

    logger.info("Distributed training initialized")
    logger.info(f"World size: {world_size}")
    logger.info(f"Global random seed: {seed} (broadcast from rank 0)")
    logger.info(f"Output directory: {args.output_dir}")

    # (3) Initialize job template
    # (config already loaded above for trainer type detection)
    logger.info(f"Loaded training config from: {args.train_config}")
    logger.info(f"Using trainer type: {trainer_type}")

    config_dest = args.output_dir / "train.yaml"
    job_template_class = _all_job_types[train_config["job_type"]]
    # Both paths restore the complete model before the first forward. Avoid
    # fetching the original Qwen LM and full Omni checkpoint on every rank.
    # An explicit DCP initializer can be partial and needs pretrained defaults.
    resume_checkpoint = None
    if single_stage_titan and args.resume_path is None:
        selected = [latest_checkpoint(args.output_dir) if rank == 0 else None]
        torch.distributed.broadcast_object_list(selected, src=0)
        resume_checkpoint = selected[0]
    if resume_checkpoint is not None and config_dest.is_file():
        saved_config = yaml.safe_load(config_dest.read_text())
        if saved_config["trainer"].get("lora") != trainer_config.get("lora"):
            raise ValueError(
                "The LoRA configuration differs from the saved run. "
                "Use a new output directory."
            )
        if "vocab_intervals" in saved_config:
            recorded = saved_config["vocab_intervals"]
            if train_config.get("vocab_intervals", recorded) != recorded:
                raise ValueError(
                    "The requested token layout differs from the saved run"
                )
            train_config["vocab_intervals"] = recorded
    native_weights = (
        single_stage_titan
        and args.resume_path is not None
        and args.resume_path.is_file()
    )
    job_template = job_template_class(
        train_config,
        is_train=True,
        load_pretrained=not (native_weights or resume_checkpoint is not None),
    )

    # (3.5) For titan trainer, build ParallelDims early to get DP rank/world
    # for data loading. With PP, all ranks in the same PP group must see the
    # same data, so we use the DP-only rank (ignoring the PP dimension).
    # The parallel_dims object is passed to the trainer to avoid double init.
    parallel_dims = None
    if trainer_type == "titan":
        from espnet3.systems.speechlm.src.model.speechlm.parallel_utils import (
            init_parallel_dims,
        )

        titan_config = train_config.get("trainer", {}).get("titan_config", {})
        parallel_dims, _, _ = init_parallel_dims(titan_config)

        # TorchTitan omits the batch mesh when its size is one.
        dp_mesh = parallel_dims.get_optional_mesh("batch")
        data_rank = dp_mesh.get_local_rank() if dp_mesh is not None else 0
        data_world_size = dp_mesh.size() if dp_mesh is not None else 1
        logger.info(
            f"Titan data loading: data_rank={data_rank}, "
            f"data_world_size={data_world_size} "
            f"(global rank={rank}, world_size={world_size})"
        )
    else:
        data_rank = rank
        data_world_size = world_size

    # (4) build data iterator factory
    loading_config = train_config["data_loading"]
    preprocessor = job_template.build_preprocessor()

    loader_state_dir = args.output_dir / "loader_state"
    loader_state_dir.mkdir(parents=True, exist_ok=True)

    train_iterator_factory = DataIteratorFactory(
        args.train_unregistered_specifier,
        args.train_registered_specifier,
        stats_dir=args.stats_dir,
        loader_state=loader_state_dir / f"train_{data_rank}_{data_world_size}.json",
        collate_fn=preprocessor.collate_fn,
        batchfy_method=loading_config["batchfy_method"],
        batch_size=loading_config["batch_size"],
        num_workers=loading_config["num_workers"],
        rank=data_rank,
        world_size=data_world_size,
        shuffle=True,
        save_loader_state=args.save_loader_state,
        seed=seed,
    )

    valid_iterator_factories = {}
    valid_iterator_args = dict(
        stats_dir=args.stats_dir,
        collate_fn=job_template.build_preprocessor(augment=False).collate_fn,
        batchfy_method=loading_config["batchfy_method"],
        batch_size=loading_config["batch_size"],
        num_workers=loading_config["num_workers"],
        rank=data_rank,
        world_size=data_world_size,
        shuffle=False,
    )

    for spec in args.valid_unregistered_specifier:
        factory = DataIteratorFactory(
            unregistered_specifier=[spec], **valid_iterator_args
        )
        valid_iterator_factories[spec] = factory
    for spec in args.valid_registered_specifier:
        factory = DataIteratorFactory(
            registered_specifier=[spec], **valid_iterator_args
        )
        valid_iterator_factories[spec] = factory

    # (5) build model
    model = job_template.build_model(parallel_dims=parallel_dims)

    # (6) Initialize wandb. With PP, activate on last-stage DP rank 0
    # (which has loss stats) instead of global rank 0.
    wandb_name = args.wandb_name or f"run_{args.output_dir.name}"
    wandb_active = rank == 0

    if wandb_active:
        wandb_argument_record = {
            "train_args": vars(args),
            "train_config": train_config,
        }
        wandb.init(
            mode=args.wandb_mode,
            project=args.wandb_project,
            name=wandb_name,
            config=wandb_argument_record,
            tags=args.wandb_tags,
            dir=str(args.output_dir),
            resume="auto",
            allow_val_change=True,
        )
    else:
        wandb.init(mode="disabled")
    logger.info(
        f"wandb initialization: mode={args.wandb_mode}, "
        f"project={args.wandb_project}, name={wandb_name}"
    )

    # (7) Initialize trainer and train
    trainer_kwargs = dict(
        train_data_factory=train_iterator_factory,
        valid_data_factories=valid_iterator_factories,
        model=model,
        resume_path=args.resume_path,
        output_dir=args.output_dir,
        trainer_args=train_config["trainer"],
    )

    if trainer_type == "deepspeed":
        from espnet3.systems.speechlm.src.trainer.deepspeed_trainer import (
            DeepSpeedTrainer,
        )

        trainer = DeepSpeedTrainer(**trainer_kwargs)
    elif trainer_type == "titan":
        trainer_kwargs["parallel_dims"] = parallel_dims
        if parallel_dims is not None and parallel_dims.pp_enabled:
            from espnet3.systems.speechlm.src.trainer.titan_trainer_pp import (
                TitanPPTrainer,
            )

            trainer = TitanPPTrainer(**trainer_kwargs)
        else:
            from espnet3.systems.speechlm.src.trainer.titan_trainer import TitanTrainer

            trainer = TitanTrainer(
                **trainer_kwargs, resume_checkpoint=resume_checkpoint
            )
    else:
        raise ValueError(
            f"Unknown trainer type: {trainer_type}. "
            f"Supported types: 'deepspeed', 'titan'"
        )

    if rank == 0:
        # Publish the matching layout only after model/checkpoint validation.
        # Resuming from exp/train.yaml itself is safe as well.
        with TemporaryDirectory(dir=args.output_dir) as staging:
            staged_config = Path(staging) / "train.yaml"
            shutil.copyfile(args.train_config, staged_config)
            record_token_layout(
                staged_config, job_template.vocab_meta["vocab_intervals"]
            )
            staged_config.replace(config_dest)
    trainer.run()
    wandb.finish()


if __name__ == "__main__":
    main()
