"""Training text of the single SentencePiece model of both languages."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from egs3.aishell_librispeech.transducer.dataset.dataset import MultilingualDataset


def gather_training_text(
    subsets: Sequence[Mapping[str, Any]], dump_root: str | Path | None = None
) -> list[str]:
    """Collect the training transcripts of both languages.

    Args:
        subsets: ``corpus``, ``split`` and optionally ``max_hours`` of each.
        dump_root: omniio dump root; defaults to ``$OMNIIO_DUMP_ROOT``.

    Returns:
        One transcript per utterance.
    """
    texts = []
    for subset in subsets:
        dataset = MultilingualDataset(dump_root=dump_root, **dict(subset))
        texts.extend(dataset.iter_field("text"))
    return texts
