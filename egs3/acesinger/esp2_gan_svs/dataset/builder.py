"""ACE-Opencpop dataset builder."""

from __future__ import annotations

import logging
import shutil
from importlib import resources
from pathlib import Path

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()


def get_hf_dataset_path(recipe_dir: str | Path, split: str) -> Path:
    """Return where ``build`` saves ``split`` as a Hugging Face dataset.

    Raises:
        ValueError: If ``split`` is not one of the configured splits.
    """
    if split not in _CFG["splits"]:
        raise ValueError(
            f"Unknown split '{split}'. Expected one of {sorted(_CFG['splits'])}"
        )
    return Path(recipe_dir) / _CFG["data_path"] / _CFG["hf_dataset_dir"] / split


def _get_song_id(segment_id: str) -> str:
    """Return the 4-digit Opencpop song id of ``acesinger_<singer>#<utt>``."""
    return segment_id.split("#", 1)[1][:4]


def _is_kept(segment_id: str, skip_songs: list[str]) -> bool:
    """Return whether a segment belongs to none of ``skip_songs``."""
    return _get_song_id(segment_id) not in skip_songs


class ACEOpencpopBuilder(DatasetBuilder):
    """Prepare and build ACE-Opencpop for the ESPnet3 GAN SVS recipe.

    The source is the ``espnet/ace-opencpop-segments`` dataset on the Hugging
    Face Hub, which already holds the segmented singing, phoneme labels and
    music scores that ``egs2/acesinger/svs1/local/data_prep.py`` derives from
    the raw ACE-Studio renderings and Opencpop annotations.
    ``prepare_source`` downloads its parquet shards, and ``build`` saves each
    split as a Hugging Face dataset (Arrow files the recipe ``Dataset`` reads
    memory-mapped), sorted by segment id and, for the training split, without
    the songs of ``skip_songs``. No audio is decoded or written here; the
    ``Dataset`` decodes and resamples each item when it is read.
    """

    def _get_dataset_root(self, recipe_dir: str | Path) -> Path:
        return Path(recipe_dir).resolve() / _CFG["dataset_path"]

    def _list_shards(self, recipe_dir: str | Path, hf_split: str) -> list[Path]:
        return sorted(
            (self._get_dataset_root(recipe_dir) / "data").glob(f"{hf_split}-*")
        )

    def is_source_prepared(self, recipe_dir: str | Path, **_kwargs) -> bool:
        """Check whether every parquet shard of every split is on disk."""
        for hf_split in _CFG["splits"].values():
            shards = self._list_shards(recipe_dir, hf_split)
            if len(shards) == 0:
                return False
            # Shards are named <split>-<index>-of-<total>.parquet.
            total = int(shards[0].stem.split("-of-")[1])
            if len(shards) != total:
                return False
        return True

    def prepare_source(self, recipe_dir: str | Path, **_kwargs) -> None:
        """Download the Hub dataset into ``dataset_path``."""
        from huggingface_hub import snapshot_download

        dataset_root = self._get_dataset_root(recipe_dir)
        dataset_root.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s to %s", _CFG["hf_repo_id"], dataset_root)
        snapshot_download(
            _CFG["hf_repo_id"], repo_type="dataset", local_dir=str(dataset_root)
        )

    def is_built(self, recipe_dir: str | Path, **_kwargs) -> bool:
        """Check whether every split has been saved completely."""
        recipe_dir = Path(recipe_dir).resolve()
        for split in _CFG["splits"]:
            # save_to_disk writes state.json after the data.
            if not (get_hf_dataset_path(recipe_dir, split) / "state.json").is_file():
                return False
        return True

    def build(self, recipe_dir: str | Path, **_kwargs) -> None:
        """Save train, valid and test as Hugging Face datasets.

        The parquet shards are read with ``num_workers`` processes into a
        temporary cache under ``hf_dataset_dir``, which is removed once the
        split is saved.

        Raises:
            RuntimeError: If a split has no parquet shard.
        """
        from datasets import Dataset

        recipe_dir = Path(recipe_dir).resolve()
        num_workers = int(_CFG["num_workers"])
        for split, hf_split in _CFG["splits"].items():
            shards = self._list_shards(recipe_dir, hf_split)
            if len(shards) == 0:
                raise RuntimeError(f"No parquet shard found for split '{hf_split}'")
            path = get_hf_dataset_path(recipe_dir, split)
            cache_dir = path.parent / f".cache_{split}"
            logger.info("Reading %d shard(s) of split '%s'", len(shards), hf_split)
            dataset = Dataset.from_parquet(
                [str(shard) for shard in shards],
                cache_dir=str(cache_dir),
                num_proc=min(num_workers, len(shards)),
            )
            # Only the training split drops the skipped songs, as in egs2.
            if split == "train" and _CFG.get("skip_songs"):
                skip_songs = [str(song) for song in _CFG["skip_songs"]]
                dataset = dataset.filter(
                    _is_kept,
                    input_columns="segment_id",
                    fn_kwargs={"skip_songs": skip_songs},
                )
            # A fixed order: collect_stats keys its dumped features by index.
            dataset = dataset.sort("segment_id")

            if path.exists():
                shutil.rmtree(path)
            dataset.save_to_disk(str(path))
            shutil.rmtree(cache_dir, ignore_errors=True)
            logger.info("Saved %d utterances to %s", len(dataset), path)
