"""LibriSpeech 960h dataset and tokenizer text, read from an omniio dump."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Sequence

from espnet3.components.data.omniio_dataset import OmniIODataset
from espnet3.utils.config_utils import load_config_with_defaults

with resources.as_file(resources.files(__package__) / "config.yaml") as _path:
    _CFG = load_config_with_defaults(str(_path), resolve=False)["dataset"]


class LibriSpeechOmniIODataset(OmniIODataset):
    """ASR items (``speech``, ``text``) of one LibriSpeech split.

    Args:
        split: LibriSpeech split, bound to ``$split``.
        min_samples: Drop utterances with this many samples or fewer.
        max_samples: Drop utterances with this many samples or more.
        dump_root: omniio dump root; defaults to ``$OMNIIO_DUMP_ROOT``.
        total_shards: Shards the rows are split into (normally the world size).
        dist_world_size: Distributed world size.

    Examples:
        >>> ds = LibriSpeechOmniIODataset("dev-clean")  # doctest: +SKIP
        >>> sorted(ds[0])  # doctest: +SKIP
        ['speech', 'text']
    """

    def __init__(
        self,
        split: str,
        min_samples: int | None = None,
        max_samples: int | None = None,
        dump_root: str | Path | None = None,
        total_shards: int | None = None,
        dist_world_size: int | None = None,
    ) -> None:
        """Select the rows of ``split`` within the length bounds."""
        super().__init__(
            query=_CFG["default_query"],
            fields={"speech": "audio", "text": "text"},
            params={
                "split": split,
                "min_samples": min_samples,
                "max_samples": max_samples,
            },
            dump_root=dump_root,
            total_shards=total_shards,
            dist_world_size=dist_world_size,
        )


def gather_training_text(
    splits: Sequence[str], dump_root: str | Path | None = None
) -> list[str]:
    """Collect the transcripts of ``splits`` for tokenizer training.

    Args:
        splits: LibriSpeech split names.
        dump_root: omniio dump root; defaults to ``$OMNIIO_DUMP_ROOT``.

    Returns:
        Transcript strings, split by split.

    Examples:
        >>> texts = gather_training_text(["dev-clean"])  # doctest: +SKIP
    """
    texts: list[str] = []
    for split in splits:
        rows = OmniIODataset(
            query=_CFG["text_query"],
            fields={"text": "text"},
            params={"split": split},
            dump_root=dump_root,
        )
        texts.extend(rows.iter_field("text"))
    return texts
