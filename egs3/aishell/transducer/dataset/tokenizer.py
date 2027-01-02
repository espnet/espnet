"""Tokenizer training text of the AISHELL-1 transducer recipe."""

from __future__ import annotations

from pathlib import Path

from egs3.aishell.transducer.dataset.dataset import AishellDataset


def gather_training_text(
    dump_root: str | Path | None = None, split: str = "train"
) -> list[str]:
    """Return the transcripts of ``split`` from the omniio dump."""
    return list(AishellDataset(split=split, dump_root=dump_root).iter_field("text"))
