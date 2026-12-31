"""Build path shared by every OWSM sub-dataset.

A corpus supplies its own source layout and its own port of the egs2
preparation script; everything around that -- locating the corpus, deciding
which splits to build, writing each split atomically, recording per-file
failures -- is the same for all of them and lives here.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable, Iterator

from egs3.owsm_v4_clean.esp2_s2t.dataset.utils import (
    check_cache_row,
    load_sub_dataset_config,
    resolve_cache_root,
)
from espnet3.components.data.dataset_builder import DatasetBuilder


class BaseOWSMBuilder(DatasetBuilder):
    """Write one OWSM utterance index per split under the cache root.

    Subclasses set the four class attributes and implement
    :meth:`is_valid_source_root` and :meth:`iter_rows`.

    Per-corpus options come from ``create_dataset.corpora.<CORPUS>``, because
    ``create_dataset`` passes the whole ``create_dataset:`` block to every
    builder with nothing in it naming the corpus.
    """

    #: Key under ``create_dataset.corpora``. The only thing a subclass must set.
    CORPUS: str = ""

    #: Filled from the subclass's own config.yaml by __init_subclass__.
    CONFIG: dict = {}
    CACHE_SUBDIR: str = ""
    SPLITS: tuple[str, ...] = ()
    SOURCE_ENV_VAR: str = ""
    PREFIX: str = ""
    LANG: str = ""
    EXPECTED_FS: int = 0

    def __init_subclass__(cls, **kwargs) -> None:
        """Read the subclass's ``config.yaml`` and set the shared attributes.

        Every sub-dataset repeated the same dozen lines of resource lookup and
        key extraction before it could get to its port. The config sits beside
        the subclass, so the base can find it.
        """
        super().__init_subclass__(**kwargs)
        config = load_sub_dataset_config(cls.__module__)
        if config is None:
            return
        cls.CONFIG = config
        builder, dataset = config["builder"], config["dataset"]
        cls.SPLITS = tuple(str(split) for split in config["splits"])
        cls.SOURCE_ENV_VAR = str(builder["source_env_var"])
        cls.EXPECTED_FS = int(builder["expected_fs"])
        cls.PREFIX = str(dataset["prefix"])
        # Absent for a corpus whose source language varies by row, such as
        # VoxPopuli; those builders put the language on the row instead.
        cls.LANG = str(dataset.get("lang", ""))
        cls.CACHE_SUBDIR = str(dataset["cache_subdir"])

    def is_valid_source_root(self, candidate: Path) -> bool:
        """Return whether ``candidate`` holds this corpus' expected files."""
        raise NotImplementedError

    def iter_rows(
        self,
        source_root: Path,
        split: str,
        failures: Iterable | None = None,
        **options,
    ) -> Iterator[dict]:
        """Yield one cache row per utterance of ``split``.

        A row that cannot be produced is written to ``failures`` and skipped,
        so a single bad file does not abort a build of millions.
        """
        raise NotImplementedError

    def resolve_source_root(self, source_dir: str | Path | None = None) -> Path:
        """Locate the corpus, from ``source_dir`` or the corpus' env var."""
        import os

        candidates = []
        if source_dir is not None:
            candidates.append(Path(source_dir))
        env_path = os.environ.get(self.SOURCE_ENV_VAR)
        if env_path:
            candidates.append(Path(env_path))

        for candidate in candidates:
            if candidate.is_dir() and self.is_valid_source_root(candidate):
                return candidate.resolve()

        checked = "\n".join(f"  - {path}" for path in candidates) or "  (none given)"
        raise FileNotFoundError(
            f"{self.CORPUS} source not found. Checked:\n{checked}\n"
            f"Set {self.SOURCE_ENV_VAR} or pass "
            f"create_dataset.corpora.{self.CORPUS}.source_dir."
        )

    def source_destination(self, corpora=None) -> Path:
        """Where a download should put this corpus, whether or not it is there.

        ``resolve_source_root`` refuses a path that does not yet hold the
        corpus, which is exactly the state ``prepare_source`` starts from.
        """
        import os

        source_dir = self.corpus_options(corpora).get("source_dir")
        if source_dir:
            return Path(source_dir)
        env_path = os.environ.get(self.SOURCE_ENV_VAR)
        if env_path:
            return Path(env_path)
        raise FileNotFoundError(
            f"Nowhere to download {self.CORPUS} to. Set {self.SOURCE_ENV_VAR} "
            f"or pass create_dataset.corpora.{self.CORPUS}.source_dir."
        )

    def corpus_options(self, corpora) -> dict:
        """Return this corpus' entry from the ``corpora`` block."""
        return dict((corpora or {}).get(self.CORPUS) or {})

    def requested_splits(self, options: dict) -> list[str]:
        """Return the splits to build, defaulting to all supported ones."""
        splits = options.get("splits") or self.SPLITS
        unknown = [split for split in splits if split not in self.SPLITS]
        if unknown:
            raise ValueError(
                f"Unknown {self.CORPUS} split(s) {unknown}; "
                f"expected any of {list(self.SPLITS)}."
            )
        return [str(split) for split in splits]

    def is_source_prepared(self, corpora=None, **_kwargs) -> bool:
        """Check that the corpus is on disk and complete."""
        try:
            self.resolve_source_root(self.corpus_options(corpora).get("source_dir"))
        except FileNotFoundError:
            return False
        return True

    #: Where to get this corpus, for a builder that cannot fetch it itself.
    #: Shown in the error, so the message says what to do rather than only
    #: what failed. A builder that overrides ``prepare_source`` ignores it.
    SOURCE_HINT: str = ""

    def prepare_source(self, corpora=None, **_kwargs) -> None:
        """Raise unless the corpus is already on disk.

        Several of OWSM's corpora are licence-gated or distributed out of
        band and cannot be downloaded by a script at all; for those this only
        reports where it looked and, where there is one, where to get it.
        """
        try:
            self.resolve_source_root(self.corpus_options(corpora).get("source_dir"))
        except FileNotFoundError as error:
            if not self.SOURCE_HINT:
                raise
            raise FileNotFoundError(f"{error}\n\n{self.SOURCE_HINT}") from error

    def is_built(self, recipe_dir, cache=None, corpora=None, **_kwargs) -> bool:
        """Check that every requested split has a cache directory."""
        root = resolve_cache_root(recipe_dir, cache, self.CACHE_SUBDIR)
        options = self.corpus_options(corpora)
        return all((root / split).is_dir() for split in self.requested_splits(options))

    def build(self, recipe_dir, cache=None, corpora=None, **_kwargs) -> None:
        """Build the missing split caches, one directory per split.

        Each split is written to a temporary directory and renamed into place,
        so an interrupted run leaves no partial index behind.
        """
        from datasets import Dataset as HFDataset

        options = self.corpus_options(corpora)
        source_root = self.resolve_source_root(options.get("source_dir"))
        root = resolve_cache_root(recipe_dir, cache, self.CACHE_SUBDIR)
        root.mkdir(parents=True, exist_ok=True)

        row_options = {
            key: value
            for key, value in options.items()
            if key not in ("source_dir", "splits")
        }

        for split in self.requested_splits(options):
            target = root / split
            if target.is_dir():
                continue
            temporary = root / f".{split}.tmp"
            scratch = root / f".{split}.gen"
            shutil.rmtree(temporary, ignore_errors=True)
            shutil.rmtree(scratch, ignore_errors=True)
            failures_path = root / f"{split}.failures.jsonl"

            def rows(split=split, failures_path=failures_path):
                """Yield one validated cache row per readable utterance.

                `split` and `failures_path` are bound as defaults because the
                generator is consumed after the loop has moved on.
                """
                with failures_path.open("w", encoding="utf-8") as failures:
                    for row in self.iter_rows(
                        source_root, split, failures=failures, **row_options
                    ):
                        yield check_cache_row(row)

            # from_generator fingerprints the generator and its defaults, not
            # the corpus, so a rebuild after the source changes returns the
            # previous run's rows and never calls the generator -- which also
            # leaves <split>.failures.jsonl unwritten. A scratch cache_dir per
            # build makes that reuse impossible.
            HFDataset.from_generator(rows, cache_dir=str(scratch)).save_to_disk(
                str(temporary)
            )
            shutil.rmtree(scratch, ignore_errors=True)
            temporary.rename(target)
