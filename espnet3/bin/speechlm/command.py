"""``espnet3 speechlm``: SpeechLM data preparation, training, export, and inference.

Subcommands:
    espnet3 speechlm train ...
    espnet3 speechlm inference ...
    espnet3 speechlm export-checkpoint ...
    espnet3 speechlm prepare-length-stats ...
    espnet3 speechlm prepare-audio-lhotse ...
    espnet3 speechlm prepare-dataset-json ...
"""

from __future__ import annotations

import argparse
from pathlib import Path


def add_train_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach training arguments to ``parser``.

    Args:
        parser: Argument parser to populate.

    Returns:
        The populated argument parser.

    Examples:
        >>> import argparse
        >>> p = add_train_arguments(argparse.ArgumentParser())
        >>> p.parse_args(["--train-config", "a.yaml", "--stats-dir", "s"]).log_level
        'INFO'
    """
    dist_group = parser.add_argument_group("Distributed Training")
    dist_group.add_argument(
        "--local-rank",
        "--local_rank",
        dest="local_rank",
        type=int,
        default=None,
        help="Local rank for distributed training (set by launcher)",
    )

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

    log_group = parser.add_argument_group("Logging")
    log_group.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level",
    )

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


def add_inference_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Attach batch inference arguments to ``parser``.

    Args:
        parser: Argument parser to populate.

    Returns:
        The populated argument parser.

    Examples:
        >>> import argparse
        >>> p = add_inference_arguments(argparse.ArgumentParser())
        >>> p.parse_args(
        ...     [
        ...         "--train-config", "t.yaml",
        ...         "--inference-config", "i.yaml",
        ...         "--model-checkpoint", "m.pt",
        ...     ]
        ... ).seed
        42
    """
    parser.add_argument(
        "--train-config",
        type=Path,
        required=True,
        help="Path to training configuration file",
    )
    parser.add_argument(
        "--inference-config",
        type=Path,
        required=True,
        help="Path to inference configuration file",
    )
    parser.add_argument(
        "--model-checkpoint",
        type=Path,
        required=True,
        help="Path to model checkpoint to load",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("exp/inference_mp"),
        help="Directory to save inference results",
    )
    parser.add_argument(
        "--test-unregistered-specifier",
        type=str,
        default=None,
        help="Unregistered test data specifier (e.g., 'asr:librispeech:test.json')",
    )
    parser.add_argument(
        "--test-registered-specifier",
        type=str,
        default=None,
        help="Registered test data specifier (e.g., 'asr:librispeech')",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of workers sharing the selected GPU",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=1,
        help="One-based GPU rank across independently launched inference jobs",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=1,
        help="Number of independently launched GPU jobs",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible inference",
    )
    return parser


def add_export_checkpoint_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Attach checkpoint export arguments to ``parser``.

    Args:
        parser: Argument parser to populate.

    Returns:
        The populated argument parser.

    Examples:
        >>> import argparse
        >>> p = add_export_checkpoint_arguments(argparse.ArgumentParser())
        >>> p.parse_args(
        ...     ["--checkpoint-dir", "ckpt", "--output", "out.pt"]
        ... ).dtype is None
        True
    """
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Path to a complete native TorchTitan DCP checkpoint directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the standalone inference checkpoint",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "bfloat16", "float16"],
        help="Optional output dtype for floating-point model tensors",
    )
    return parser


def add_prepare_length_stats_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Attach length-statistics collection arguments to ``parser``.

    Args:
        parser: Argument parser to populate.

    Returns:
        The populated argument parser.

    Examples:
        >>> import argparse
        >>> p = add_prepare_length_stats_arguments(argparse.ArgumentParser())
        >>> p.parse_args(["--train-config", "t.yaml"]).num_workers
        1
    """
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


def add_prepare_audio_lhotse_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Attach Kaldi-to-Lhotse audio preparation arguments to ``parser``.

    Args:
        parser: Argument parser to populate.

    Returns:
        The populated argument parser.

    Examples:
        >>> import argparse
        >>> p = add_prepare_audio_lhotse_arguments(argparse.ArgumentParser())
        >>> p.parse_args(["--wav-scp", "wav.scp", "--output-dir", "out"]).num_jobs
        4
    """
    parser.add_argument(
        "--wav-scp",
        type=str,
        required=True,
        help="Path to Kaldi wav.scp file",
    )
    parser.add_argument(
        "--segments",
        type=str,
        default=None,
        help="Path to Kaldi segments file (optional)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for Lhotse manifest files",
    )
    parser.add_argument(
        "--num-jobs",
        type=int,
        default=4,
        help="Number of parallel jobs for processing",
    )
    parser.add_argument(
        "--log-level",
        type=lambda x: x.upper(),
        default="INFO",
        choices=("ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"),
        help="Logging level",
    )
    return parser


def add_prepare_dataset_json_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Attach dataset JSON preparation arguments to ``parser``.

    Args:
        parser: Argument parser to populate.

    Returns:
        The populated argument parser.

    Examples:
        >>> import argparse
        >>> p = add_prepare_dataset_json_arguments(argparse.ArgumentParser())
        >>> p.parse_args(
        ...     ["--triplets", "text1,a.txt,text", "--output-json", "out.json"]
        ... ).output_json
        'out.json'
    """
    parser.add_argument(
        "--triplets",
        type=str,
        nargs="+",
        required=True,
        help="List of name,path,reader triplets "
        "(e.g., audio1,/path/to/audio,lhotse_audio "
        "or text1,/path/to/text,text "
        "or dialogue,/path/to/dialogues.jsonl,dialogue)",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        required=True,
        help="Output JSON file path",
    )
    parser.add_argument(
        "--log-level",
        type=lambda x: x.upper(),
        default="INFO",
        choices=("ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"),
        help="Logging level",
    )
    return parser


def _run_train(args: argparse.Namespace) -> int:
    """Run ``espnet3 speechlm train``."""
    from espnet3.bin.speechlm.train import run

    return run(args)


def _run_inference(args: argparse.Namespace) -> int:
    """Run ``espnet3 speechlm inference``."""
    from espnet3.bin.speechlm.inference import run

    return run(args)


def _run_export_checkpoint(args: argparse.Namespace) -> int:
    """Run ``espnet3 speechlm export-checkpoint``."""
    from espnet3.bin.speechlm.export_checkpoint import run

    return run(args)


def _run_prepare_length_stats(args: argparse.Namespace) -> int:
    """Run ``espnet3 speechlm prepare-length-stats``."""
    from espnet3.bin.speechlm.prepare_length_stats import run

    return run(args)


def _run_prepare_audio_lhotse(args: argparse.Namespace) -> int:
    """Run ``espnet3 speechlm prepare-audio-lhotse``."""
    from espnet3.bin.speechlm.prepare_audio_lhotse import run

    return run(args)


def _run_prepare_dataset_json(args: argparse.Namespace) -> int:
    """Run ``espnet3 speechlm prepare-dataset-json``."""
    from espnet3.bin.speechlm.prepare_dataset_json import run

    return run(args)


def add_arguments(subparsers) -> argparse.ArgumentParser:
    """Add the ``speechlm`` command group to the ``espnet3`` subparsers.

    Args:
        subparsers: The ``espnet3`` command's ``argparse`` subparsers object.

    Returns:
        The ``speechlm`` parser.

    Examples:
        >>> import argparse
        >>> parser = argparse.ArgumentParser(prog="espnet3")
        >>> _ = add_arguments(parser.add_subparsers(dest="command"))
        >>> args = parser.parse_args(
        ...     [
        ...         "speechlm", "export-checkpoint",
        ...         "--checkpoint-dir", "ckpt", "--output", "out.pt",
        ...     ]
        ... )
        >>> args.speechlm_command
        'export-checkpoint'
    """
    parser = subparsers.add_parser(
        "speechlm",
        help="run SpeechLM data preparation, training, export, and inference",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    verbs = parser.add_subparsers(dest="speechlm_command", required=True)

    train_parser = verbs.add_parser(
        "train",
        help="run distributed SpeechLM training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_train_arguments(train_parser)
    train_parser.set_defaults(func=_run_train)

    inference_parser = verbs.add_parser(
        "inference",
        help="run multi-process batch SpeechLM inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_inference_arguments(inference_parser)
    inference_parser.set_defaults(func=_run_inference)

    export_parser = verbs.add_parser(
        "export-checkpoint",
        help="export a TorchTitan DCP checkpoint for inference (merging LoRA)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_export_checkpoint_arguments(export_parser)
    export_parser.set_defaults(func=_run_export_checkpoint)

    stats_parser = verbs.add_parser(
        "prepare-length-stats",
        help="collect per-example sequence length statistics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_prepare_length_stats_arguments(stats_parser)
    stats_parser.set_defaults(func=_run_prepare_length_stats)

    lhotse_parser = verbs.add_parser(
        "prepare-audio-lhotse",
        help="prepare Lhotse manifests from Kaldi wav.scp and segments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_prepare_audio_lhotse_arguments(lhotse_parser)
    lhotse_parser.set_defaults(func=_run_prepare_audio_lhotse)

    dataset_parser = verbs.add_parser(
        "prepare-dataset-json",
        help="prepare a SpeechLM dataset JSON manifest from multimodal sources",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_prepare_dataset_json_arguments(dataset_parser)
    dataset_parser.set_defaults(func=_run_prepare_dataset_json)

    return parser
