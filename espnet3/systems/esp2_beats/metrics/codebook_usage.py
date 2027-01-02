"""Codebook usage of BEATs tokenization targets."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from espnet3.components.metrics.base_metric import BaseMetric
from espnet3.contract import Field


class CodebookUsage(BaseMetric):
    """Summarize how a BEATs tokenizer uses its codebook on one test set.

    Reads the ``target.scp`` written by the BEATs ``infer`` stage and
    reports how many codebook entries the targets use and how evenly. A
    collapsed tokenizer (a few codes covering most patches) shows up as low
    ``usage`` and ``perplexity``, well before it shows up downstream; the
    random-projection tokenizer of iteration 0 gives a reference point.

    Declared input:

    - ``target`` (``text``): the token ids of one item, separated by spaces.
      An item without ids (an empty string) is allowed and adds nothing.

    Declared outputs, all computed from the code counts of the whole test
    set (never averaged over batches):

    - ``num_tokens``: number of target ids (patches) in the test set.
    - ``used_codes``: number of distinct codebook ids that occur.
    - ``usage``: ``used_codes / codebook_size``.
    - ``entropy``: entropy of the code distribution in bits.
    - ``perplexity``: ``2 ** entropy``; equals ``codebook_size`` for a
      uniform distribution over all codes.

    State:
        ``code_counts``: occurrences of each codebook id, a list whose length
        is a multiple of ``codebook_size``. It is a ``"cat"`` state, so
        merging the states of several ranks appends one block of
        ``codebook_size`` counts per rank; :meth:`compute` adds the blocks.

    Args:
        codebook_size: Number of codebook entries (``codebook_vocab_size``).

    Raises:
        ValueError: If ``codebook_size`` is not positive.

    Examples:
        Configure it in ``metrics.yaml``; ``inputs`` binds the declared
        ``target`` to ``<test_name>/target.scp``:

        .. code-block:: yaml

            metrics:
              - metric:
                  _target_: >-
                    espnet3.systems.esp2_beats.metrics.codebook_usage.CodebookUsage
                  codebook_size: 1024
                inputs:
                  target: target

        With the ``target.scp`` lines ``0 3 3 1 2`` and ``1 3 0``:

        >>> metric = CodebookUsage(codebook_size=4)
        >>> metric.update(target=["3 3 1 2", "3 0"])
        >>> metric.compute()
        {'num_tokens': 6, 'used_codes': 4, 'usage': 1.0, 'entropy': 1.7925, \
'perplexity': 3.4641}
    """

    inputs = (Field("target", "text"),)
    outputs = (
        Field("num_tokens", "number"),
        Field("used_codes", "number"),
        Field("usage", "number"),
        Field("entropy", "number"),
        Field("perplexity", "number"),
    )

    def __init__(self, codebook_size: int = 1024):
        """Store the codebook size and register the code counts."""
        if codebook_size <= 0:
            raise ValueError(f"codebook_size must be positive: {codebook_size}")
        self.codebook_size = int(codebook_size)
        super().__init__()
        self.add_state("code_counts", [0] * self.codebook_size, "cat")

    def _total_counts(self) -> np.ndarray:
        """Return the per-code counts, adding the blocks of merged states."""
        counts = np.asarray(self.code_counts, dtype=np.int64)
        return counts.reshape(-1, self.codebook_size).sum(axis=0)

    def update(self, *, target: Sequence[str]) -> None:
        """Add the code occurrences of one batch to the state.

        Args:
            target: One string of space-separated token ids per item.

        Raises:
            ValueError: If a token is not an integer, or an id is outside
                ``[0, codebook_size)``.

        Examples:
            >>> metric = CodebookUsage(codebook_size=4)
            >>> metric.update(target=["3 3 1", ""])
            >>> metric.code_counts
            [0, 1, 0, 2]
        """
        counts = self._total_counts()
        for position, row in enumerate(target):
            ids = np.asarray(row.split(), dtype=np.int64)
            if ids.size == 0:
                continue
            if ids.min() < 0 or ids.max() >= self.codebook_size:
                raise ValueError(
                    f"target[{position}]: ids must be in [0, {self.codebook_size}), "
                    f"got [{ids.min()}, {ids.max()}]. Check codebook_size."
                )
            counts += np.bincount(ids, minlength=self.codebook_size)
        self.code_counts = [int(count) for count in counts]

    def compute(self) -> Dict[str, float]:
        """Return the codebook statistics of everything added so far.

        Returns:
            ``num_tokens``, ``used_codes``, ``usage``, ``entropy`` and
            ``perplexity``; the last three are rounded to 4 places.

        Raises:
            ValueError: If no token id was added.

        Examples:
            >>> metric = CodebookUsage(codebook_size=16)
            >>> metric.update(target=["5 5 5", "5"])
            >>> metric.compute()["perplexity"]
            1.0
        """
        counts = self._total_counts()
        num_tokens = int(counts.sum())
        if num_tokens == 0:
            raise ValueError("nothing to score: the targets contain no target ids")
        probs = counts[counts > 0] / num_tokens
        # `+ 0.0` turns the -0.0 of a single-code distribution into 0.0.
        entropy = float(-(probs * np.log2(probs)).sum()) + 0.0
        used_codes = int((counts > 0).sum())
        return {
            "num_tokens": num_tokens,
            "used_codes": used_codes,
            "usage": round(used_codes / self.codebook_size, 4),
            "entropy": round(entropy, 4),
            "perplexity": round(2.0**entropy, 4),
        }
