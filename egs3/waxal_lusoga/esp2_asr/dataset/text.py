"""Tokenizer training text for the WAXAL Lusoga recipe.

The data-handling rules of this recipe allow the tokenizer to see only the
transcripts of the clean training split (``train_clean``). Validation and test
text, outside Lusoga text and the public transcript files of other copies of
WAXAL must never reach it. :func:`gather_training_text` therefore refuses any
other split instead of silently reading it.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List

#: The only split whose text may train the tokenizer.
TOKENIZER_SPLIT = "train_clean"


def gather_training_text(
    manifest_dir: str | Path,
    split: str = TOKENIZER_SPLIT,
) -> List[str]:
    """Return the normalized transcripts of the clean training split.

    Args:
        manifest_dir: Directory of the manifests written by ``create_dataset``
            (``<split>.tsv`` with a ``norm_text`` column).
        split: Must be ``train_clean``; any other value is refused.

    Returns:
        One normalized transcript per clip, in manifest order.

    Raises:
        ValueError: If ``split`` is not ``train_clean``.
        FileNotFoundError: If the manifest does not exist.
        RuntimeError: If the manifest holds no text.

    Examples:
        >>> gather_training_text("data/manifests", split="test_clean")
        Traceback (most recent call last):
        ...
        ValueError: tokenizer text may come only from 'train_clean', not 'test_clean'
    """
    if split != TOKENIZER_SPLIT:
        raise ValueError(
            f"tokenizer text may come only from {TOKENIZER_SPLIT!r}, not {split!r}"
        )
    path = Path(manifest_dir) / f"{split}.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found for tokenizer text: {path}")
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        texts = [row["norm_text"] for row in rows if row["norm_text"].strip()]
    if not texts:
        raise RuntimeError(f"No transcript text found in {path}")
    return texts
