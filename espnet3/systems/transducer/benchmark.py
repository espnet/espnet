"""Peak GPU memory and time of one training step with each transducer loss.

``python -m espnet3.systems.transducer.benchmark --config <training config>``
builds the model of a recipe's training config with a dummy vocabulary, swaps
its transducer loss, and runs forward and backward on random audio. The CTC
loss of the config is kept. The table gives the peak of
``torch.cuda.max_memory_allocated`` (weights and activations, no optimizer
state) and the median time of a step after warm-up.
"""

import argparse
import copy
import multiprocessing
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Optional

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

import espnet3.systems.base.system  # noqa: F401  (registers the resolvers)
from espnet3.utils.config_utils import load_and_merge_config

_LOSSES = "espnet3.systems.transducer.src.losses."
# Row label: (loss class, arguments). None keeps only the other losses.
VARIANTS = {
    "none (CTC only)": None,
    "RNN-T": ("rnnt.RNNTLoss", {}),
    "RNN-T, torchaudio": ("backends.TorchaudioRNNTLoss", {}),
    "RNN-T, fused batch 4": ("memory.FusedBatchRNNTLoss", {}),
    "RNN-T, flash": ("memory.FlashRNNTLoss", {}),
    "RNN-T, flash + kernels": ("memory.FlashRNNTLoss", {"kernels": True}),
    "RNN-T, pruned": ("pruned.PrunedRNNTLoss", {}),
    "RNN-T, pruned + kernels": ("pruned.PrunedRNNTLoss", {"kernels": True}),
    "TDT": ("tdt.TDTLoss", {}),
    "TDT + kernels": ("tdt.TDTLoss", {"kernels": True}),
    "TDT, pruned": ("pruned.PrunedTDTLoss", {}),
    "TDT, pruned + kernels": ("pruned.PrunedTDTLoss", {"kernels": True}),
}
# Lattice positions held together at a vocabulary of 5000; scaled inversely.
_JOINT_ROWS = {"FlashRNNTLoss": 200000}
_DEFAULT_JOINT_ROWS = 25000


def build_model(config_path: str, variant: str, vocab_size: int) -> torch.nn.Module:
    """Build the model of a training config with the loss of ``variant``.

    Args:
        config_path: Training config of a transducer recipe.
        variant: Key of :data:`VARIANTS`.
        vocab_size: Size of the dummy vocabulary, including blank.

    Returns:
        The model, in training mode.

    """
    config = load_and_merge_config(
        Path(config_path),
        config_name="training.yaml",
        default_package="egs3.TEMPLATE.transducer",
        resolve=False,
    )
    tokens = ["<blank>"] + [f"t{i}" for i in range(1, vocab_size)]
    config.model.token_list = tokens
    model = OmegaConf.to_container(config.model, resolve=True)
    losses = {"ctc": copy.deepcopy(model["losses"]["ctc"])}
    if VARIANTS[variant] is not None:
        name, kwargs = VARIANTS[variant]
        loss = {"_target_": _LOSSES + name, **kwargs}
        cls = name.split(".")[1]
        if cls in ("FlashRNNTLoss", "PrunedRNNTLoss", "TDTLoss", "PrunedTDTLoss"):
            rows = _JOINT_ROWS.get(cls, _DEFAULT_JOINT_ROWS)
            loss["max_joint_rows"] = max(1, rows * 5000 // vocab_size)
        losses["transducer"] = loss
    model["losses"] = losses
    return instantiate(model).train()


def run_step(model, batch: int, seconds: float, labels: int, vocab_size: int) -> None:
    """Run forward and backward once on random audio and labels."""
    device = next(model.parameters()).device
    samples = int(seconds * 16000)
    out = model(
        speech=0.1 * torch.randn(batch, samples, device=device),
        speech_lengths=torch.full((batch,), samples, device=device),
        text=torch.randint(1, vocab_size, (batch, labels), device=device),
        text_lengths=torch.full((batch,), labels, device=device),
    )
    out[0].backward()
    model.zero_grad(set_to_none=True)


def measure(
    config_path: str,
    variant: str,
    batch: int,
    vocab_size: int,
    seconds: float,
    labels: int,
    steps: int = 3,
) -> Optional[tuple]:
    """Return ``(peak GiB, seconds per step)``, or None if out of memory."""
    torch.manual_seed(0)
    model = build_model(config_path, variant, vocab_size).to("cuda")
    try:
        # Warm up, which also compiles the kernels.
        for _ in range(2):
            run_step(model, batch, seconds, labels, vocab_size)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(steps):
            start = time.perf_counter()
            run_step(model, batch, seconds, labels, vocab_size)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        return torch.cuda.max_memory_allocated() / 2**30, statistics.median(times)
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        del model
        torch.cuda.empty_cache()


def isolated(function, *args) -> str:
    """Return the table cells of a measurement run in its own process.

    A loss that crashes the CUDA context, instead of running out of memory,
    then fails its own row only.
    """
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        try:
            result = pool.submit(function, *args).result()
        except (BrokenProcessPool, RuntimeError) as error:
            return f"failed ({type(error).__name__}) | -"
    return "OOM | -" if result is None else "%.2f | %.3f" % result


def main(argv=None) -> None:
    """Print one table per vocabulary size and batch size."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Training config of a recipe")
    parser.add_argument("--vocab_sizes", type=int, nargs="+", default=[5000])
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--labels", type=int, default=60)
    args = parser.parse_args(argv)
    properties = torch.cuda.get_device_properties(0)
    print(
        f"{properties.name}, {properties.total_memory / 2**30:.0f} GiB,"
        f" torch {torch.__version__}, {args.seconds:g} s of audio,"
        f" {args.labels} labels"
    )
    for vocab_size in args.vocab_sizes:
        for batch in args.batch_sizes:
            print(f"\nvocab {vocab_size}, batch {batch}")
            print("| loss | peak GiB | s/step |\n| --- | --- | --- |")
            for variant in VARIANTS:
                cells = isolated(
                    measure,
                    args.config,
                    variant,
                    batch,
                    vocab_size,
                    args.seconds,
                    args.labels,
                )
                print(f"| {variant} | {cells} |", flush=True)


if __name__ == "__main__":
    main()
