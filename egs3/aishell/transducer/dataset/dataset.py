"""AISHELL-1 dataset: rows selected by SQL from the omniio dump."""

from __future__ import annotations

import os
from importlib import resources
from pathlib import Path

from espnet3.components.data.omniio_dataset import OmniIODataset
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
QUERY = str(_CONFIG["dataset"]["query"])
SPLITS = ("train", "dev", "test")


class AishellDataset(OmniIODataset):
    """ASR items (``speech``, ``text``) of one AISHELL-1 split.

    Args:
        split: ``train``, ``dev`` or ``test``.
        dump_root: omniio dump root; defaults to ``$OMNIIO_DUMP_ROOT``.
        total_shards: Shards the rows are split into (normally the world size).
        dist_world_size: Distributed world size; defaults to ``total_shards``.

    Raises:
        ValueError: If ``split`` is unknown or no dump root is given.
    """

    def __init__(
        self,
        split: str,
        dump_root: str | Path | None = None,
        total_shards: int | None = None,
        dist_world_size: int | None = None,
    ) -> None:
        """Check the query against the dump."""
        if split not in SPLITS:
            raise ValueError(f"Unknown split '{split}'. Expected one of {SPLITS}")
        root = dump_root or os.environ.get("OMNIIO_DUMP_ROOT")
        if not root:
            raise ValueError("Set dump_root or OMNIIO_DUMP_ROOT")
        super().__init__(
            query=QUERY,
            fields={"speech": "audio", "text": "text"},
            params={"split": split, "root": str(root)},
            dump_root=root,
            total_shards=total_shards,
            dist_world_size=dist_world_size,
        )
