#!/usr/bin/env python3
# Copyright 2025 Jinchuan Tian (Carnegie Mellon University)
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Multi-processing inference script for SpeechLM with data sharding."""

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import soundfile as sf
import torch
import torch.multiprocessing as mp
import yaml

from espnet3.bin.speechlm.command import add_inference_arguments
from espnet3.systems.speechlm.src.dataloader.iterator import (
    DataIteratorFactory,
    _parse_data_specifier,
)
from espnet3.systems.speechlm.src.model import _all_job_types
from espnet3.systems.speechlm.src.utils.checkpoint_utils import load_checkpoint
from espnet3.systems.speechlm.src.utils.data_utils import to_device


def get_parser() -> argparse.ArgumentParser:
    """Build argument parser for SpeechLM batch inference."""
    parser = argparse.ArgumentParser(
        description="SpeechLM Multi-Processing Inference Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    return add_inference_arguments(parser)


def setup_worker_logger(rank: int) -> logging.Logger:
    """Set up logger for worker process.

    Args:
        rank: Worker rank/ID

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(f"inference_worker_{rank}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # Create formatter
    formatter = logging.Formatter(
        f"[Worker-{rank}] [%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


@torch.no_grad()
def inference_worker(
    rank: int,
    world_size: int,
    train_config_path: Path,
    inference_config_path: Path,
    model_checkpoint_path: Path,
    unregistered_specifier: str,
    registered_specifier: str,
    output_dir: Path,
    seed: int,
):
    """Run a single sharded inference worker process."""
    # Set up logger for this worker
    logger = setup_worker_logger(rank)
    logger.info(f"Starting inference worker (rank {rank}/{world_size})")

    torch.cuda.set_device("cuda:0")

    # Load configs in worker
    with open(train_config_path, "r") as f:
        train_config = yaml.safe_load(f)

    with open(inference_config_path, "r") as f:
        inference_config = yaml.safe_load(f)

    job_template_class = _all_job_types[train_config["job_type"]]
    # the checkpoint loaded strictly below carries every weight
    job_template = job_template_class(
        train_config, is_train=False, load_pretrained=False
    )

    # Build model and preprocessor in worker
    model = job_template.build_model()
    model = load_checkpoint(model, model_checkpoint_path)
    model.prepare_inference()
    dtype = inference_config.get("dtype", "bfloat16")
    dtype = getattr(torch, dtype)
    model = model.to(device="cuda", dtype=dtype).eval()
    preprocessor = job_template.build_preprocessor()

    # Build data iterator with sharding
    iterator_factory = DataIteratorFactory(
        unregistered_specifier=(
            [unregistered_specifier] if unregistered_specifier else []
        ),
        registered_specifier=[registered_specifier] if registered_specifier else [],
        collate_fn=preprocessor.collate_fn,
        num_workers=0,
        rank=rank,
        world_size=world_size,
        sequential_load=True,
    )

    output_dir = output_dir / f"inference_rank{rank}"
    output_dir.mkdir(exist_ok=True, parents=True)
    output_file = output_dir / "results.json"

    test_iterator = iterator_factory.build_iter()
    results = dict()
    logger.info("Starting inference on data shard")

    for idx, sample in enumerate(test_iterator):

        sample = to_device(sample, "cuda", dtype=dtype)
        task, data_name, example_id = sample.pop("keys")[0]

        # Reset random seed for each sample for independent reproducibility
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        logger.info(f"Processing sample {idx}: {task}/{data_name}/{example_id}")
        messages, _ = model.inference(inference_config, **sample)

        for idx, (role, modality, content) in enumerate(messages):
            if modality == "audio":
                audio, length, sample_rate = content
                audio, length = audio[0], length[0]
                audio = audio.cpu().float().numpy()

                content = output_dir / f"{example_id}_segment{idx + 1}.wav"
                sf.write(content, audio.T, sample_rate)

                messages[idx][2] = str(content)
            elif modality == "text":
                content = content[0]
                messages[idx][2] = content

            logger.info(
                f"Segment {idx}, role={role}, modality={modality}, content={content}"
            )

        results[example_id] = messages
        with open(output_file, "wb") as writer:
            writer.write(
                json.dumps(
                    results, indent=4, ensure_ascii=False, sort_keys=False
                ).encode("utf_8")
            )


def run(args: argparse.Namespace) -> int:
    """Run multi-processing SpeechLM inference from parsed CLI arguments."""
    if args.num_workers < 1 or args.world_size < 1:
        raise ValueError("--num-workers and --world-size must be positive")
    if not 1 <= args.rank <= args.world_size:
        raise ValueError("--rank must be between 1 and --world-size")

    if not torch.cuda.is_available():
        print("Error: CUDA is not available. This script requires GPU.")
        return 1

    if not args.test_registered_specifier and not args.test_unregistered_specifier:
        raise ValueError(
            "Provide either --test-registered-specifier or "
            "--test-unregistered-specifier"
        )
    if args.test_registered_specifier and args.test_unregistered_specifier:
        raise ValueError(
            "Provide only one of --test-registered-specifier or "
            "--test-unregistered-specifier"
        )

    unregistered, registered = _parse_data_specifier(
        [args.test_unregistered_specifier] if args.test_unregistered_specifier else [],
        [args.test_registered_specifier] if args.test_registered_specifier else [],
    )
    specifiers = unregistered or registered
    if not specifiers:
        raise ValueError("Provide a nonempty test data specifier")
    output_dir = args.output_dir / "_".join(specifiers[0][:2])
    output_dir.mkdir(parents=True, exist_ok=True)

    mp.set_start_method("spawn", force=True)

    processes = []
    rank_idx = args.rank - 1  # Rank provided from 1 rather than 0
    start_rank = rank_idx * args.num_workers
    end_rank = (rank_idx + 1) * args.num_workers
    for rank in range(start_rank, end_rank):
        p = mp.Process(
            target=inference_worker,
            args=(
                rank,
                args.world_size * args.num_workers,
                args.train_config,
                args.inference_config,
                args.model_checkpoint,
                args.test_unregistered_specifier or "",
                args.test_registered_specifier or "",
                output_dir,
                args.seed,
            ),
        )
        p.start()
        processes.append(p)

    # Wait for all workers
    for p in processes:
        p.join()

    failures = [p.exitcode for p in processes if p.exitcode != 0]
    if failures:
        raise RuntimeError(f"Inference workers failed with exit codes: {failures}")

    print("All workers completed!")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI arguments and launch SpeechLM inference."""
    parser = get_parser()
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
