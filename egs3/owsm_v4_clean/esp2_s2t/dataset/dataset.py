"""Read path shared by every OWSM sub-dataset."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
from datasets import load_from_disk

from egs3.owsm_v4_clean.esp2_s2t.dataset.utils import (
    cache_root,
    lang_token,
    sub_dataset_config,
    task_token,
)
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field

#: The rate the preprocessor pads to; a corpus at another rate is conformed
#: on read. Sub-datasets that must not be touched set ``target_fs: 0``.
TARGET_FS = 16000


def read_span(
    wav_path: str,
    start_time: float,
    end_time: float,
    target_fs: int = TARGET_FS,
    channel: int | None = None,
) -> np.ndarray:
    """Read ``[start_time, end_time)`` from one file, mono at ``target_fs``.

    The span is located in the file's own timebase and only then conformed,
    so the seek is exact whatever the file's rate.

    The mixture is not uniform and the preprocessor pads every utterance to a
    fixed window at one rate, so a span that arrives at another rate is read
    as the wrong duration and drifts from its own timestamp tokens: BABEL is
    8 kHz (with a few 48 kHz recordings), Switchboard 8 kHz two-channel,
    CommonVoice mp3 32 kHz. egs2 hid this in format_wav_scp.py, which
    resampled on the way into the dump; there is no equivalent stage here.

    Args:
        wav_path: The file to read.
        start_time: Span start, in seconds.
        end_time: Span end, in seconds.
        target_fs: Rate to return; ``0`` leaves the file's own rate alone.
        channel: Which channel a multi-channel file is one speaker of. Left
            ``None``, the channels are averaged, which is what a recording of
            one source in several microphones wants and what a two-speaker
            telephone call does not.
    """
    with sf.SoundFile(wav_path) as handle:
        rate = handle.samplerate
        handle.seek(int(round(start_time * rate)))
        frames = int(round((end_time - start_time) * rate))
        span = handle.read(frames=frames, dtype="float32", always_2d=False)

    if span.ndim == 2:
        span = span[:, channel] if channel is not None else span.mean(axis=1)
    if target_fs and rate != target_fs:
        import soxr

        span = soxr.resample(span, rate, target_fs)
    return np.ascontiguousarray(span, dtype="float32")


class BaseOWSMDataset(BaseDataset):
    """OWSM samples for one split of one corpus.

    Every sub-dataset writes the same cache columns, so they differ only in
    where that cache lives and which splits exist, both of which are read
    from the subclass's own ``config.yaml``.

    Rows come back in the order they were written: no filtering, sorting or
    reindexing, so ``__len__`` cannot drift from the shape files that
    ``collect_stats`` keys by position in the combined dataset.

    ``stride`` is the one exception, and the reason it exists is validation.
    The nine dev splits are over a million utterances, which costs about a
    tenth of a training epoch on every epoch of seventy. Lightning's
    ``limit_val_batches`` cannot be used instead: the valid loader does not
    shuffle, so a prefix of the concatenated dev sets is one corpus and a
    bit, and ``valid/loss`` is what selects the checkpoints that get
    averaged. Striding each corpus by the same factor shrinks every dev set
    in proportion, so the mixture a validation epoch sees is the one the full
    dev set would have shown. It is deterministic, so two runs validate on
    the same utterances. Leave it at 1 for anything keyed by position.

    Args:
        split: A name listed in ``SPLITS``.
        recipe_dir: Recipe root, used to resolve a relative cache dir.
        cache: The recipe's ``cache`` block, giving ``cache_dir``.
        stride: Keep every ``stride``-th row; 1, the default, keeps all.

    Raises:
        ValueError: If ``split`` is unknown or ``stride`` is below 1.
        FileNotFoundError: If the split has not been built.
    """

    fields = (
        Field("speech", "audio"),
        Field("text", "text"),
        Field("text_prev", "text"),
        Field("text_ctc", "text"),
    )

    #: Both filled from the sub-dataset's own config.yaml.
    CACHE_SUBDIR: str = ""
    SPLITS: tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs) -> None:
        """Read the subclass's ``config.yaml``, as :class:`BaseOWSMBuilder` does."""
        super().__init_subclass__(**kwargs)
        config = sub_dataset_config(cls.__module__)
        if config is None:
            return
        cls.SPLITS = tuple(str(split) for split in config["splits"])
        cls.CACHE_SUBDIR = str(config["dataset"]["cache_subdir"])

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        cache: dict | None = None,
        stride: int = 1,
    ) -> None:
        """Open one built split of this corpus's cache.

        Args:
            split: Split name; must be one of the corpus's configured splits.
            recipe_dir: Recipe root. Defaults to the package's own directory.
            cache: The recipe's `cache` block, naming where the cache lives.
            stride: Keep every ``stride``-th row, from the first. The default,
                1, keeps all of them.

        Raises:
            ValueError: If ``split`` is unknown or ``stride`` is below 1.
        """
        self.split = str(split)
        self.stride = int(stride)
        if self.stride < 1:
            raise ValueError(f"stride must be at least 1, got {stride}")
        if self.split not in self.SPLITS:
            raise ValueError(
                f"Unknown split '{self.split}'. Expected one of: "
                f"{', '.join(self.SPLITS)}"
            )

        recipe_root = (
            Path(recipe_dir)
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        split_dir = cache_root(recipe_root, cache, self.CACHE_SUBDIR) / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"{self.CACHE_SUBDIR} split '{self.split}' is not built: "
                f"{split_dir}. Run the create_dataset stage first."
            )
        self._rows = load_from_disk(str(split_dir))

    def __len__(self) -> int:
        """Return the number of utterances this view exposes."""
        return (len(self._rows) + self.stride - 1) // self.stride

    def channel_for(self, row: dict) -> int | None:
        """Return which channel of a multi-channel file this row is.

        ``None`` averages the channels, which suits a recording of one source
        through several microphones. A corpus whose channels are different
        speakers -- a telephone call, where a row is one side -- overrides
        this, because averaging would put both speakers in every sample.
        """
        return None

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return one sample, composing the lang/task prefix and reading audio."""
        row = self._rows[int(idx) * self.stride]
        # The prefix is composed here rather than stored, so the ISO 639-3
        # spelling can change without rebuilding the cache.
        prefix = lang_token(row["lang"]) + task_token(
            row["task"], row["tgt_lang"] or None
        )
        return {
            "speech": read_span(
                row["wav_path"],
                row["start_time"],
                row["end_time"],
                channel=self.channel_for(row),
            ),
            "text": prefix + row["text"],
            "text_prev": row["text_prev"],
            "text_ctc": row["text_ctc"],
        }


#: The leading tags of a reference: ``<lang><task>``, e.g. ``<eng><asr>`` or
#: ``<eng><st_deu>``.
_PREFIX = re.compile(r"^\s*<(?P<lang>[^<>]+)>\s*<(?P<task>[^<>]+)>")


class PromptFromTags:
    """Read each utterance's ``<lang><task>`` tags into its own columns.

    OWSM is told which language and task to produce. egs2 does this per test
    set with ``--lang_sym``/``--task_sym``, but one OWSM cache holds every
    direction at once, so it has to be per utterance instead. The s2t
    ``Inference`` takes them as the ``language`` and ``task`` inputs, named
    without their brackets, which is what this adds.

    The model is given the reference's *tags*, never its words, so the
    transcript or translation is still produced from audio alone. It does
    mean language and task identification are not being evaluated -- the
    same limitation egs2 has, where both are fixed for the whole set.

    ``text`` is left as it is: the metrics read the task off its tags to
    decide which rows are theirs, and strip them before scoring.

    Examples:
        >>> PromptFromTags()({"text": "<eng><st_deu> hallo"})["task"]
        'st_deu'
    """

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Return ``sample`` with ``language`` and ``task`` added, if tagged."""
        match = _PREFIX.match(sample.get("text") or "")
        if match is None:
            return sample
        return {
            **sample,
            "language": match.group("lang"),
            "task": match.group("task"),
        }


#: The cache columns :func:`iter_text` needs, and how many rows it reads at a
#: time.
_TEXT_COLUMNS = ["lang", "task", "tgt_lang", "text"]
_TEXT_BATCH_SIZE = 5000


def iter_text(recipe_dir, cache: dict | None, entries: list) -> Iterator[str]:
    """Yield the text stream of every row of every ``(corpus, split)`` entry.

    The tokenizer needs exactly what the model will see -- the ``<lang><task>``
    prefix and the timestamps included -- but not the audio, so this reads the
    cache columns directly rather than going through :class:`BaseOWSMDataset`.
    It is a generator: the mixture's text does not fit in memory, and the
    caller samples from the stream.

    Args:
        recipe_dir: Recipe root, used to resolve a relative cache dir.
        cache: The recipe's ``cache`` block, giving ``cache_dir``.
        entries: ``[{"corpus": <cache_subdir>, "split": <split>}, ...]``.
    """
    for entry in entries:
        corpus, split = entry["corpus"], entry["split"]
        split_dir = cache_root(recipe_dir, cache, corpus) / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"{corpus} split '{split}' is not built: {split_dir}. "
                "Run the create_dataset stage first."
            )
        # Four of the ten columns, in batches. Reading a row at a time
        # materialises wav_path, the timestamps and the two auxiliary text
        # streams as well, which over the mixture's 53 M rows is the
        # difference between a gather of tens of minutes and one of days:
        # measured at 377 rows/s against 45,650 on CommonVoice.
        rows = load_from_disk(str(split_dir)).select_columns(_TEXT_COLUMNS)
        for batch in rows.iter(batch_size=_TEXT_BATCH_SIZE):
            for lang, task, target, text in zip(
                batch["lang"], batch["task"], batch["tgt_lang"], batch["text"]
            ):
                yield lang_token(lang) + task_token(task, target or None) + text
