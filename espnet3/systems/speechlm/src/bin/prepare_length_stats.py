#!/usr/bin/env python3
# Copyright 2025 Jinchuan Tian (Carnegie Mellon University)
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Script for collecting sequence length statistics for efficient batching."""

import argparse
import json
import logging
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Tuple

import yaml

from espnet3.systems.speechlm.src.dataloader.iterator import DataIteratorFactory
from espnet3.systems.speechlm.src.dataloader.task_conf import parse_data_specifier
from espnet3.systems.speechlm.src.model import _all_job_types


def get_parser() -> argparse.ArgumentParser:
    """Build argument parser for length statistics preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare Length Statistics for SpeechLM",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Configuration
    parser.add_argument(
        "--train-config",
        type=Path,
        required=True,
        help="Path to training configuration file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("exp/stats"),
        help="Directory to save length statistics",
    )

    # Data specifiers - simplified with helper function
    for split in ["train", "valid"]:
        for spec_type in ["unregistered", "registered"]:
            if spec_type == "unregistered":
                format_str = "task:name:data_json[:factor]"
                example = "asr:librispeech:train.json:2.0"
            else:
                format_str = "task:name[:factor]"
                example = "tts:ljspeech:1.5"

            parser.add_argument(
                f"--{split}-{spec_type}-specifier",
                type=str,
                action="append",
                default=[],
                help=f"One {spec_type} {split} specifier; repeat for more datasets. "
                f"Format: '{format_str}' (e.g., '{example}')",
            )

    # Processing options
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of worker processes for data loading",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level",
    )

    return parser


def worker(
    preprocessor,
    rank: int,
    world_size: int,
    unregistered_spec: str = "",
    registered_spec: str = "",
):
    """Worker function to collect length statistics for a data shard."""
    factory = DataIteratorFactory(
        unregistered_specifier=[unregistered_spec] if unregistered_spec else [],
        registered_specifier=[registered_spec] if registered_spec else [],
        rank=rank,
        world_size=world_size,
        shuffle=False,
        sequential_load=True,
        num_workers=0,
        collate_fn=lambda x: x[0],
    )
    if not factory.batched_examples:
        # A small dataset can have fewer examples than workers.
        return {}

    stats = {}
    for key, data_dict in factory.build_iter():
        key = tuple(key)
        stats[key] = preprocessor.find_length(key, data_dict)

        if len(stats) % 1000 == 0:
            logging.getLogger(__name__).info(
                f"Worker {rank}: Processed {len(stats)} entries"
            )

    return stats


def collect_length_stats(
    preprocessor, num_workers: int, spec_type: str, specifier: str
) -> Dict[Tuple[str, ...], int]:
    """Collect length statistics from all worker processes.

    Args:
        preprocessor: Data preprocessor
        num_workers: Number of parallel workers
        spec_type: Either "unregistered" or "registered"
        specifier: The data specifier string

    Returns:
        Aggregated statistics dictionary
    """
    # Set up keyword arguments based on spec type
    kwargs = {
        "unregistered_spec": specifier if spec_type == "unregistered" else "",
        "registered_spec": specifier if spec_type == "registered" else "",
    }

    # Run workers in parallel
    with Pool(num_workers) as pool:
        results = [
            pool.apply_async(
                worker, args=(preprocessor, rank, num_workers), kwds=kwargs
            )
            for rank in range(num_workers)
        ]

        # Aggregate results from all workers
        aggregated_stats = {}
        for result in results:
            aggregated_stats.update(result.get())

    return aggregated_stats


def save_stats(stats: Dict[Tuple[str, ...], int], output_file: Path) -> None:
    """Save statistics dictionary to JSONL file."""
    logger = logging.getLogger(__name__)

    if not stats:
        raise ValueError(f"No examples found while collecting {output_file}")

    # A later invocation reuses existing files. Only publish a complete JSONL.
    with TemporaryDirectory(dir=output_file.parent, prefix=".speechlm-stats-") as tmp:
        pending = Path(tmp) / output_file.name
        with pending.open("w", encoding="utf-8") as f:
            for (_, _, example_id), length in stats.items():
                f.write(json.dumps({example_id: length}) + "\n")
        pending.replace(output_file)

    total_frames = sum(stats.values())
    logger.info(
        f"Saved {len(stats)} entries to {output_file} | "
        f"Total: {total_frames} frames | "
        f"Avg: {total_frames / len(stats):.1f} frames/entry"
    )


def main():
    """Main entry point for length statistics preparation."""
    # Parse arguments
    args = get_parser().parse_args()

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s (%(module)s:%(lineno)d) [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger(__name__)
    logger.info("Starting length statistics preparation")

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all specifiers to process and reject conflicting stats targets.
    specifiers = []
    stats_sources = {}
    for split in ["train", "valid"]:
        for spec_type in ["unregistered", "registered"]:
            for spec in getattr(args, f"{split}_{spec_type}_specifier"):
                parsed = parse_data_specifier(
                    spec, registered=spec_type == "registered"
                )
                task, data_name = parsed[:2]
                output_file = args.output_dir / f"stats_{task}_{data_name}.jsonl"
                source = (
                    Path(parsed[2]).resolve() if spec_type == "unregistered" else None
                )
                origin = (spec_type, source)
                if stats_sources.setdefault(output_file, origin) != origin:
                    raise ValueError(f"Conflicting SpeechLM datasets for {output_file}")
                specifiers.append((spec_type, spec, output_file))

    preprocessor = None
    for spec_type, specifier, output_file in specifiers:
        # Skip if already exists
        if output_file.is_file() and output_file.stat().st_size:
            logger.info(f"Skipping {specifier} - stats already exist")
            continue

        if preprocessor is None:
            with args.train_config.open(encoding="utf-8") as f:
                config = yaml.safe_load(f)
            # Lengths use tokenizer IDs and audio frame rates. The encoder
            # weights are discarded by build_preprocessor's worker copies.
            audio_config = config.get("multimodal_io", {}).get("continuous_audio")
            if audio_config is not None:
                # Transformers checks the training kernel even at construction.
                # No attention is evaluated during CPU length collection.
                audio_config["attn_implementation"] = "eager"
            preprocessor = _all_job_types[config["job_type"]](
                config, is_train=True, load_pretrained=False
            ).build_preprocessor()

        logger.info(f"Processing {spec_type} specifier: {specifier}")
        stats = collect_length_stats(
            preprocessor, args.num_workers, spec_type, specifier
        )
        save_stats(stats, output_file)


if __name__ == "__main__":
    main()
