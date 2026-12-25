"""AISHELL-1 and LibriSpeech from their omniio dumps."""

from __future__ import annotations

import os
from pathlib import Path

from egs3.aishell.transducer.dataset.dataset import QUERY as AISHELL_QUERY
from egs3.librispeech_100.esp2_asr.dataset.omniio.dataset import (
    DEFAULT_QUERY as LIBRISPEECH_QUERY,
)
from espnet3.components.data.omniio_dataset import OmniIODataset

_QUERIES = {"aishell": AISHELL_QUERY, "librispeech": LIBRISPEECH_QUERY}
# Keep utterances, in an order fixed by the hash of their IDs, up to
# `$max_samples` samples of audio.
_SUBSET_QUERY = """
SELECT * FROM (
  SELECT q.*, sum(q.length) OVER (ORDER BY md5(q.id), q.id) AS total_samples
  FROM ({query}) AS q
) WHERE total_samples <= $max_samples
ORDER BY id
"""


class MultilingualDataset(OmniIODataset):
    """ASR items (``speech``, ``text``) of one of the two corpora.

    Args:
        corpus: ``aishell`` or ``librispeech``.
        split: Split of that corpus.
        max_hours: Keep a fixed subset of at most this much audio.
        dump_root: omniio dump root; defaults to ``$OMNIIO_DUMP_ROOT``.
        total_shards: Shards the rows are split into (normally the world size).
        dist_world_size: Distributed world size; defaults to ``total_shards``.

    Raises:
        ValueError: If ``corpus`` is unknown or no dump root is given.

    Examples:
        >>> ds = MultilingualDataset("librispeech", "dev-clean")  # doctest: +SKIP
        >>> sorted(ds[0])  # doctest: +SKIP
        ['speech', 'text']
    """

    def __init__(
        self,
        corpus: str,
        split: str,
        max_hours: float | None = None,
        dump_root: str | Path | None = None,
        total_shards: int | None = None,
        dist_world_size: int | None = None,
    ) -> None:
        """Build the query of the corpus and check it against the dump."""
        if corpus not in _QUERIES:
            raise ValueError(f"Unknown corpus '{corpus}': {sorted(_QUERIES)}")
        root = dump_root or os.environ.get("OMNIIO_DUMP_ROOT")
        if not root:
            raise ValueError("Set dump_root or OMNIIO_DUMP_ROOT")
        query, params = _QUERIES[corpus], {"split": split}
        if corpus == "aishell":
            params["root"] = str(root)
        if max_hours is not None:
            query = _SUBSET_QUERY.format(query=query)
            params["max_samples"] = int(max_hours * 3600 * 16000)
        super().__init__(
            query=query,
            fields={"speech": "audio", "text": "text"},
            params=params,
            dump_root=root,
            total_shards=total_shards,
            dist_world_size=dist_world_size,
        )
