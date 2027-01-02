"""LibriSpeech dataset: rows selected by SQL from the omniio dump."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any, Mapping

from espnet3.components.data.omniio_dataset import OmniIODataset
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)["dataset"]


class LibriSpeechOmniIODataset(OmniIODataset):
    """ASR items (``speech``, ``text``) of one split, selected by a DuckDB query.

    Args:
        query: DuckDB query over the omniio dump; defaults to ``default_query``
            in ``dataset/config.yaml``, one split joined on utterance ID.
        split: Shorthand for ``params={"split": split}``.
        params: Values for the query's ``$name`` parameters.
        dump_root: omniio dump root; defaults to ``$OMNIIO_DUMP_ROOT``.
        total_shards: Shards the rows are split into (normally the world size).
        dist_world_size: Distributed world size; defaults to ``total_shards``.
        shard_by: Column whose hash picks each row's shard.
    """

    def __init__(
        self,
        query: str | None = None,
        split: str | None = None,
        params: Mapping[str, Any] | None = None,
        dump_root: str | Path | None = None,
        total_shards: int | None = None,
        dist_world_size: int | None = None,
        shard_by: str = "id",
    ) -> None:
        """Check ``query`` (or the default one) against the dump."""
        params = dict(params or {})
        if split is not None:
            params.setdefault("split", split)
        super().__init__(
            query=query or str(_CONFIG["default_query"]),
            fields={"speech": "audio", "text": "text"},
            params=params,
            dump_root=dump_root,
            total_shards=total_shards,
            dist_world_size=dist_world_size,
            shard_by=shard_by,
        )
