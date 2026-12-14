"""Mini-batches of chunks drawn per epoch with power-law category weights."""

import math
from collections import defaultdict
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from typeguard import typechecked

from espnet2.samplers.abs_sampler import AbsSampler
from espnet2.samplers.category_power_sampler import (
    category_power_weights,
    largest_remainder_counts,
)

Chunk = Tuple[str, int, int]


def capped_counts(
    weights: Sequence[float],
    sizes: Sequence[int],
    total: int,
    max_repeat: Optional[float],
) -> np.ndarray:
    """Allocate a total by weights without exceeding repetition caps.

    Args:
        weights: Share of each category, summing to 1 (e.g.
            ``category_power_weights``).
        sizes: Number of chunks in each category.
        total: Total number of chunks to allocate.
        max_repeat: The factor in the floor(max_repeat * size) cap on each
            category's count, or None.

    Returns:
        Integer category counts that sum to total.

    Raises:
        ValueError: If max_repeat is less than 1, NaN or infinite.
    """
    weights = np.asarray(weights, dtype=float)
    sizes = np.asarray(sizes, dtype=int)
    if max_repeat is None:
        return largest_remainder_counts(total * weights, total)
    if not (math.isfinite(max_repeat) and max_repeat >= 1):
        raise ValueError(f"max_repeat must be a finite number >= 1: {max_repeat}")

    # The value as written (e.g. 1.14), so that 1.14 * 50 gives 57, not 56.
    rho = Fraction(repr(float(max_repeat)))
    caps = np.array([min(total, math.floor(rho * size)) for size in sizes])
    uncapped = largest_remainder_counts(total * weights, total)
    if np.all(uncapped <= caps):
        return uncapped

    counts = np.zeros(len(weights), dtype=int)
    remaining = np.ones(len(weights), dtype=bool)
    remaining_total = total
    while remaining.any():
        indices = np.flatnonzero(remaining)
        shares = remaining_total * weights[indices] / weights[indices].sum()
        over_cap = shares >= caps[indices]
        if not over_cap.any():
            counts[indices] = largest_remainder_counts(shares, remaining_total)
            break
        fixed = indices[over_cap]
        counts[fixed] = caps[fixed]
        remaining[fixed] = False
        remaining_total -= int(caps[fixed].sum())

    assert counts.sum() == total
    assert np.all(counts <= caps)
    return counts


class CategoryPowerChunkSampler(AbsSampler):
    r"""Draws the chunks of each epoch so that categories are balanced.

    Used by ``--chunk_random_access`` with ``--chunk_upsampling_factor``. Each
    chunk ``(sequence id, start, end)`` belongs to the category of its sequence
    (``utt2category``). With :math:`n_c` chunks in category :math:`c`,
    :math:`N = \sum_c n_c` and :math:`\beta` the upsampling factor, an epoch has
    :math:`T` chunks (:math:`T = N`, or ``num_batches * batch_size`` when that
    is smaller), of which category :math:`c` gets

    .. math:: m_c \approx T \frac{n_c^\beta}{\sum_{c'} n_{c'}^\beta}.

    With ``max_repeat`` :math:`\rho`, :math:`m_c` is at most
    :math:`\lfloor\rho n_c\rfloor`; quota above a cap is redistributed over
    the other categories by their power-law weights. With fractional
    :math:`\rho`, some chunks may be drawn :math:`\lceil\rho\rceil` times.

    :math:`n_c` is the number of chunks of category :math:`c`, not its
    duration as in CategoryPowerSampler (bins). The two differ by the part of
    a sequence that is not a whole chunk; --chunk_random_access puts the end
    of every sequence in a chunk (and, with --chunk_discard_short_samples
    false, a sequence shorter than a chunk in one), so every sequence counts.

    This is the power-law weighting of CategoryPowerSampler (``batch_type
    catpow``; Pratap et al., "Scaling Speech Technology to 1,000+ Languages",
    https://arxiv.org/abs/2305.13516) applied to chunks; both compute the
    shares with ``category_power_weights``. Unlike CategoryPowerSampler, which
    draws the category of each utterance at random, m_c is fixed (rounded so
    that the m_c sum to T, ``largest_remainder_counts``), so every epoch has
    the same number of chunks per category.

    :math:`\beta = 1` keeps every chunk once (the sizes of the categories),
    :math:`\beta = 0` gives every category the same number of chunks. With
    :math:`m_c = q n_c + r`, each epoch takes every chunk of the category
    :math:`q` times (a new order each time) and :math:`r` more, without
    replacement within the epoch. The :math:`r` chunks walk the category
    across epochs: :math:`K = \lceil n_c / r \rceil` consecutive epochs form a
    cycle, one random order of the :math:`n_c` chunks, of which each epoch takes
    the next :math:`r`; the last epoch of a cycle, left with fewer, adds the
    first chunks of a second random order that it does not hold yet. So every
    chunk of a category that is drawn less than once per epoch is drawn within
    each cycle of K epochs, and none twice in an epoch, while
    :math:`m_c` stays the same every epoch.

    The drawn chunks are shuffled and split into mini-batches of about
    ``batch_size`` chunks, as UnsortedBatchSampler splits its keys.
    ``generate(seed)`` draws epoch ``seed - self.seed``: the iterator passes
    the epoch (from 1) plus its seed, which is the seed of this sampler.
    Epochs 1 to K form the first cycle, K + 1 to 2K the second, and so on.

    Args:
        chunks: All chunks, (sequence id, start, end).
        utt2category: Category of each sequence id.
        batch_size: Chunks per mini-batch.
        upsampling_factor: beta, in [0, 1].
        max_repeat: The value :math:`\rho` in the cap
            :math:`\lfloor\rho n_c\rfloor` on a category's draws per epoch.
            Must be at least 1. With a fractional value, some chunks may be
            drawn :math:`\lceil\rho\rceil` times. None applies no cap.
        num_batches: Draw only num_batches * batch_size chunks per epoch (when
            fewer than N), with the same shares, so that category_counts()
            holds for the mini-batches that are used.
        seed: The seed of the walk and the shuffles; ``__iter__`` draws
            epoch 1.
        rank, world_size: With distributed training, each rank keeps the
            chunks ``rank::world_size`` of every mini-batch (all ranks draw
            the same mini-batches, as they share the seed).
    """

    @typechecked
    def __init__(
        self,
        chunks: Sequence[Chunk],
        utt2category: Dict[str, str],
        batch_size: int,
        upsampling_factor: float,
        num_batches: Optional[int] = None,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        *,
        max_repeat: Optional[float] = None,
    ):
        if not 0.0 <= upsampling_factor <= 1.0:
            raise ValueError(
                f"upsampling_factor must be in [0, 1]: {upsampling_factor}"
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive: {batch_size}")
        if num_batches is not None and num_batches <= 0:
            raise ValueError(f"num_batches must be positive: {num_batches}")
        if len(chunks) == 0:
            raise ValueError("no chunks")
        self.category2chunks: Dict[str, List[Chunk]] = defaultdict(list)
        for chunk in chunks:
            if chunk[0] not in utt2category:
                raise KeyError(f"{chunk[0]} is not in utt2category")
            self.category2chunks[utt2category[chunk[0]]].append(chunk)
        self.categories = sorted(self.category2chunks)
        sizes = [len(self.category2chunks[c]) for c in self.categories]
        total = len(chunks)
        if num_batches is not None:
            total = min(total, num_batches * batch_size)
        counts = capped_counts(
            category_power_weights(sizes, upsampling_factor),
            sizes,
            total,
            max_repeat,
        )
        self.num_drawn = {i: int(n) for i, n in enumerate(counts)}
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        if batch_size < world_size:
            raise RuntimeError(
                f"The batch-size must be equal or more than world_size: "
                f"{batch_size} < {world_size}"
            )

    def category_counts(self) -> Dict[str, Tuple[int, int]]:
        """(chunks in the data, chunks drawn per epoch) of each category."""
        return {
            c: (len(self.category2chunks[c]), self.num_drawn[i])
            for i, c in enumerate(self.categories)
        }

    def _rng(self, *keys: int) -> np.random.Generator:
        """A generator for (self.seed, *keys); negative keys are folded."""
        return np.random.default_rng([self.seed % 2**32] + [k % 2**32 for k in keys])

    def _walk(self, ci: int, n: int, r: int, epoch: int) -> np.ndarray:
        """The r chunk indices (of n) of category ci in this epoch's walk."""
        cycle, k = divmod(epoch - 1, -(-n // r))  # epochs count from 1
        part = self._rng(ci, cycle, 0).permutation(n)[k * r : (k + 1) * r]
        if len(part) < r:  # the last epoch of the cycle
            free = np.ones(n, dtype=bool)
            free[part] = False
            extra = self._rng(ci, cycle, 1).permutation(n)
            part = np.concatenate([part, extra[free[extra]][: r - len(part)]])
        return part

    def generate(self, seed: int) -> List[List[Chunk]]:
        """The mini-batches of epoch ``seed - self.seed``."""
        epoch = seed - self.seed
        drawn: List[Chunk] = []
        for i, c in enumerate(self.categories):
            pool = self.category2chunks[c]
            repeats, rest = divmod(self.num_drawn[i], len(pool))
            rng = self._rng(i, epoch, 2)
            idx = [rng.permutation(len(pool)) for _ in range(repeats)]
            if rest:
                idx.append(self._walk(i, len(pool), rest, epoch))
            if not idx:  # a quota of 0 (possible with num_batches)
                continue
            drawn.extend(pool[j] for j in np.concatenate(idx).astype(int))
        order = self._rng(epoch, 3).permutation(len(drawn))
        drawn = [drawn[j] for j in order]
        # the split of UnsortedBatchSampler (drop_last=False)
        n = max(len(drawn) // self.batch_size, 1)
        batches = [
            drawn[k * len(drawn) // n : (k + 1) * len(drawn) // n] for k in range(n)
        ]
        if self.num_batches is not None:
            batches = batches[: self.num_batches]
        if self.world_size > 1:
            for batch in batches:
                if len(batch) < self.world_size:
                    # a rank would get an empty mini-batch
                    raise RuntimeError(
                        f"The batch-size must be equal or more than world_size: "
                        f"{len(batch)} < {self.world_size}"
                    )
            batches = [b[self.rank :: self.world_size] for b in batches]
        return batches

    def __len__(self) -> int:
        n = max(sum(self.num_drawn.values()) // self.batch_size, 1)
        return n if self.num_batches is None else min(n, self.num_batches)

    def __iter__(self):
        return iter(self.generate(self.seed + 1))

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(N-categories={len(self.categories)}, "
            f"batch_size={self.batch_size}, num_batches={len(self)})"
        )
