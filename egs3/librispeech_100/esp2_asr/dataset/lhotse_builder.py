"""LibriSpeech 100h dataset builder using Lhotse."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

try:
    from lhotse.recipes import prepare_librispeech
except ImportError:
    prepare_librispeech = None

from egs3.librispeech_100.esp2_asr.dataset.builder import (
    LibriSpeech100Builder,
    resolve_source_root,
)
from egs3.librispeech_100.esp2_asr.dataset.data_utils import LHOTSE_ELEMENTS

from espnet3.utils.config_utils import load_config_with_defaults


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("lhotse_config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()


class LibriSpeech100LhotseBuilder(LibriSpeech100Builder):
    """Writes Lhotse recording/supervision manifests for LibriSpeech 100h.

    Source validation (``is_source_prepared``/``prepare_source``) is
    inherited unchanged from :class:`LibriSpeech100Builder`: both builders
    read the same ``config.yaml`` (``lhotse_config.yaml`` extends it), so they
    can never disagree about where the raw corpus lives or which splits it
    must contain.
    """

    def __init__(self, file_format: str = "jsonl.gz") -> None:
        """Set the manifest file format.

        Args:
            file_format: Lhotse serialization format for the written/read
                manifests, such as ``"jsonl.gz"``.
        """
        self.file_format = file_format

    def dataset_dir(self, dataset_dir: str | Path | None = None) -> Path:
        """Resolve the directory manifests are written to and read from."""
        return (
            Path(dataset_dir) if dataset_dir is not None else Path(_CFG["dataset_dir"])
        )

    def _is_manifest_ready(self, dataset_dir: str | Path | None) -> bool:
        resolved = self.dataset_dir(dataset_dir)
        return all(
            (resolved / f"{split}_{element}.{self.file_format}").is_file()
            for split in _CFG["required_splits"]
            for element in LHOTSE_ELEMENTS
        )

    def is_built(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        dataset_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether the source is available and manifests are written."""
        return self.is_source_prepared(
            recipe_dir=recipe_dir, source_dir=source_dir
        ) and self._is_manifest_ready(dataset_dir)

    def build(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        dataset_dir: str | Path | None = None,
        num_jobs: int = 8,
        **_kwargs,
    ) -> None:
        """Validate the LibriSpeech source and write Lhotse manifests.

        Args:
            recipe_dir: Recipe root directory.
            source_dir: Optional override pointing to a LibriSpeech parent/root.
            dataset_dir: Optional override for where manifests are written.
            num_jobs: Worker count passed to ``lhotse.recipes.prepare_librispeech``.
            **_kwargs: Unused extra options for API compatibility.

        Raises:
            FileNotFoundError: If the LibriSpeech root or required splits are
                missing.
            RuntimeError: If ``lhotse`` is not installed.
        """
        self.prepare_source(recipe_dir=recipe_dir, source_dir=source_dir)
        if self._is_manifest_ready(dataset_dir):
            return

        if prepare_librispeech is None:
            raise RuntimeError(
                "lhotse is required to build Lhotse manifests. "
                "Please install it with `pip install lhotse`."
            )

        recipe_root = Path(recipe_dir).resolve()
        source_root = resolve_source_root(recipe_root, source_dir=source_dir)
        out_dir = self.dataset_dir(dataset_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        manifests = prepare_librispeech(
            corpus_dir=source_root,
            dataset_parts=set(_CFG["required_splits"]),
            num_jobs=num_jobs,
        )
        for split, split_manifests in manifests.items():
            for element in LHOTSE_ELEMENTS:
                split_manifests[element].to_file(
                    out_dir / f"{split}_{element}.{self.file_format}"
                )
