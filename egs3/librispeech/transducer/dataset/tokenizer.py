"""Tokenizer training text, selected by SQL from the omniio text dump."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from espnet3.components.data.omniio_dataset import OmniIODataset
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)["dataset"]


def gather_training_text(
    dump_root: str | Path | None = None,
    split: str = "train-clean-100",
    query: str | None = None,
) -> list[str]:
    """Return the transcripts for the ``train_tokenizer`` stage.

    Args:
        dump_root: omniio dump root; defaults to ``$OMNIIO_DUMP_ROOT``.
        split: Split bound to ``$split`` of the query.
        query: DuckDB query returning ``id`` and the text blob columns;
            defaults to ``text_query`` in ``dataset/config.yaml``.
    """
    texts = OmniIODataset(
        query=query or str(_CONFIG["text_query"]),
        fields={"text": "text"},
        params={"split": split},
        dump_root=dump_root,
    )
    return list(texts.iter_field("text"))
