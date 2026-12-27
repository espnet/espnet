"""S2T system built on the ESPnet2 S2T task."""

from __future__ import annotations

import copy
import logging
import os
import random
import time
from pathlib import Path
from typing import ClassVar, Iterable, List

import lightning as L
import torch
from hydra.utils import instantiate

from espnet3.contract.stages import StageSpec
from espnet3.parallel.parallel import set_parallel
from espnet3.systems.base.system import BaseSystem
from espnet3.systems.base.training import _build_trainer, _ensure_directories
from espnet3.systems.esp2_s2t.src.symbols import load_symbols
from espnet3.systems.esp2_s2t.src.tokenizers.sentencepiece import train_sentencepiece

logger = logging.getLogger(__name__)


def _reservoir_sample(lines: Iterable[str], k: int | None, seed: int):
    """Return ``(sample, seen)``, keeping at most ``k`` lines in memory.

    A seeded reservoir sample spans the whole stream, so the vocabulary is not
    biased toward whichever corpus is written first, and only the sample is
    held in memory.
    """
    if k is None:
        kept = [line for line in lines]
        return kept, len(kept)

    rng = random.Random(seed)
    kept: List[str] = []
    seen = 0
    for line in lines:
        seen += 1
        if len(kept) < k:
            kept.append(line)
            continue
        index = rng.randrange(seen)
        if index < k:
            kept[index] = line
    return kept, seen


class ESP2S2TSystem(BaseSystem):
    """ESPnet2 S2T training and evaluation.

    The system adds ``train_tokenizer`` to the stages of :class:`BaseSystem`
    and changes ``collect_stats``.

    ``train_tokenizer`` trains a SentencePiece model for a recipe that builds
    its own vocabulary, such as OWSM. The S2T text stream is tagged
    (``"<eng><asr><0.00> ...<4.74>"``), so the tags are passed to
    SentencePiece as ``user_defined_symbols``; otherwise it splits ``<eng>``
    into ``<``, ``e``, ``n``, ``g``, ``>``. A recipe that fine-tunes a
    checkpoint with its own vocabulary, such as Whisper, has no ``tokenizer``
    block, and the stage does nothing.

    Config shape under ``tokenizer``::

        tokenizer:
          vocab_size: 50000
          model_type: bpe
          save_path: ${data_dir}/bpe_50000
          nlsyms: {_target_: ...}
          text_builder: {_target_: ..., ...}

    ``collect_stats`` keeps the ``model.normalize`` setting of the config and
    can make the token shape files 2-D. See :meth:`collect_stats`.
    """

    stages: ClassVar[tuple[StageSpec, ...]] = (
        StageSpec(name="create_dataset", config="training", log_dir="data_dir"),
        StageSpec(
            name="train_tokenizer", config="training", log_dir="tokenizer.save_path"
        ),
        StageSpec(name="collect_stats", config="training", log_dir="stats_dir"),
        StageSpec(name="train", config="training", log_dir="exp_dir"),
        StageSpec(name="infer", config="inference", log_dir="inference_dir"),
        StageSpec(name="measure", config="metrics", log_dir="metrics_dir"),
        StageSpec(
            name="pack_model",
            config=("training", "publication"),
            log_dir="pack_model.meta_dir",
        ),
        StageSpec(
            name="upload_model", config="publication", log_dir="pack_model.meta_dir"
        ),
        StageSpec(name="pack_demo", config="demo", log_dir="pack.out_dir"),
        StageSpec(name="upload_demo", config="demo", log_dir="pack.out_dir"),
    )

    def train(self, *args, **kwargs):
        """Train the model, training the tokenizer first when it is missing.

        Raises:
            RuntimeError: If neither ``dataset`` nor ``dataset_dir`` is set on
                the training config.
        """
        self._reject_stage_args("train", args, kwargs)

        dataset_dir = getattr(self.training_config, "dataset_dir", None)
        dataset_config = getattr(self.training_config, "dataset", None)
        if dataset_dir is None and dataset_config is None:
            raise RuntimeError(
                "training_config.dataset or training_config.dataset_dir must be "
                "set for training."
            )

        if self._tokenizer_config() is not None and not self._has_tokenizer():
            self.train_tokenizer()

        return super().train()

    def collect_stats(self, *args, **kwargs):
        """Collect the statistics training needs, keeping ``model.normalize``.

        After the statistics are written, the vocabulary size is appended to
        the shape of every stream named in ``tokenizer.vocab_scaled_shapes``.

        Args:
            *args: Must be empty.
            **kwargs: Must be empty.

        Raises:
            TypeError: If any stage argument is passed.

        Notes:
            Do not replace this method with ``collect_stats`` from
            ``espnet3.systems.base.training``. That function removes
            ``normalize`` and ``normalize_conf`` from ``config.model``, and
            ``espnet2.tasks.s2t`` sets ``default="utterance_mvn"`` for
            ``normalize``. Removing the key therefore adds the default
            normalizer.

            A recipe that fine-tunes Whisper sets ``normalize: null``,
            because the Whisper encoder expects its own log-mel scaling. An
            extra normalizer changes the input features, and training then
            runs on the wrong features without an error. The keys are also
            removed in place, so the change would reach a ``train`` stage
            that runs in the same process.

            A recipe that trains from scratch sets ``normalize: global_mvn``,
            whose ``stats_file`` is what this stage writes. ``GlobalMVN``
            loads that file when the model is built, so the model built here
            uses a copy of the config with ``normalize: null``. The normalizer
            does not affect the statistics: ``collect_feats`` returns the
            frontend output. The training config is left unchanged.

            With a large vocabulary the decoder logits dominate GPU memory, so
            a ``numel`` batcher has to weigh a token stream by its length
            times the vocabulary size. ``tokenizer.vocab_scaled_shapes``
            names those streams, usually ``text`` and ``text_prev``.
            ``text_ctc`` is projected from the encoder, so its cost is already
            in the speech shape.
        """
        self._reject_stage_args("collect_stats", args, kwargs)
        start = time.perf_counter()
        config = self.stage_configs["collect_stats"]
        _ensure_directories(config)

        if config.get("parallel"):
            set_parallel(config.parallel)

        if config.get("seed") is not None:
            L.seed_everything(int(config.seed), workers=True)

        torch.set_float32_matmul_precision("high")

        # normalize and normalize_conf are kept. See the Notes above.
        model_config = config.get("model")
        if model_config is not None and model_config.get("normalize") is not None:
            config = copy.deepcopy(config)
            config.model.normalize = None
            config.model.pop("normalize_conf", None)
        trainer = _build_trainer(config)
        trainer.collect_stats()
        self._append_vocab_size_to_text_shapes()
        logger.info(
            "Collect stats finished in %.2fs | exp_dir=%s stats_dir=%s",
            time.perf_counter() - start,
            config.exp_dir,
            getattr(config, "stats_dir", None),
        )

    def _tokenizer_config(self):
        """Return the ``tokenizer`` block, or ``None`` when there is none."""
        return getattr(self.training_config, "tokenizer", None)

    def _vocab_size(self) -> int:
        """Vocabulary size: the number of lines in the token list."""
        tokens = Path(self.training_config.tokenizer.save_path) / "tokens.txt"
        with tokens.open(encoding="utf-8") as stream:
            return sum(1 for _ in stream)

    def _append_vocab_size_to_text_shapes(self) -> None:
        """Rewrite each ``<stream>_shape`` from ``L`` to ``L,V`` in place."""
        tokenizer_config = self._tokenizer_config()
        # Empty by default: only a numel batch_bins budget reads these.
        streams = (
            list(getattr(tokenizer_config, "vocab_scaled_shapes", None) or [])
            if tokenizer_config is not None
            else []
        )
        if not streams:
            return
        stats_dir = Path(self.training_config.stats_dir)
        vocab = self._vocab_size()
        for mode in ("train", "valid"):
            mode_dir = stats_dir / mode
            missing = [
                stream
                for stream in streams
                if not (mode_dir / f"{stream}_shape").is_file()
            ]
            if missing:
                raise RuntimeError(
                    f"tokenizer.vocab_scaled_shapes lists {', '.join(missing)}, "
                    f"but no matching shape file exists under {mode_dir}. "
                    "Training reads these shapes to bound the batch size."
                )
            for stream in streams:
                path = mode_dir / f"{stream}_shape"
                lines = []
                for line in path.read_text(encoding="utf-8").splitlines():
                    uid, _, shape = line.partition(" ")
                    # Already 2-D, so a rerun is idempotent.
                    lines.append(line if "," in shape else f"{uid} {shape},{vocab}")
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                logger.info(
                    "[%s] %s -> %d entries, vocab %d",
                    mode,
                    path.name,
                    len(lines),
                    vocab,
                )

    def _has_tokenizer(self) -> bool:
        """Return whether a trained model and its token list are both present."""
        tokenizer_config = self.training_config.tokenizer
        output_path = Path(tokenizer_config.save_path)
        model = output_path / f"{tokenizer_config.model_type}.model"
        tokens = output_path / "tokens.txt"
        return model.is_file() and tokens.is_file()

    def _special_symbols(self) -> List[str]:
        """Symbols SentencePiece must keep whole, from ``tokenizer.nlsyms``.

        There is no default, because the list depends on which languages and
        tasks the corpora emit.
        """
        tokenizer_config = self.training_config.tokenizer
        symbols = getattr(tokenizer_config, "nlsyms", None)
        if symbols is None:
            raise RuntimeError(
                "training_config.tokenizer.nlsyms must list the special "
                "symbols. Without them SentencePiece splits <eng> into "
                "'<', 'e', 'n', 'g', '>' and the task tokens never survive "
                "tokenization."
            )
        return load_symbols(symbols)

    def _training_text_path(self) -> Path:
        """Return where the gathered tokenizer text goes, honouring train_file."""
        tokenizer_config = self.training_config.tokenizer
        configured = getattr(tokenizer_config, "train_file", None)
        if configured:
            return Path(configured)
        data_dir = getattr(self.training_config, "data_dir", None)
        if data_dir:
            return Path(data_dir) / "train_tokenizer" / "train.txt"
        return Path(tokenizer_config.save_path) / "train.txt"

    def _gather_text(self, train_text_path: Path) -> List[str]:
        """Return the tokenizer training text, reusing it when already built.

        The gather walks every corpus in the mixture and can take hours, so an
        existing file is reused. Set ``tokenizer.reuse_existing_text: false``
        to raise instead.
        """
        tokenizer_config = self.training_config.tokenizer
        if train_text_path.exists():
            if not getattr(tokenizer_config, "reuse_existing_text", True):
                raise RuntimeError(
                    f"Tokenizer training text already exists: {train_text_path}"
                )
            logger.info("Reusing tokenizer text at %s", train_text_path)
            return train_text_path.read_text(encoding="utf-8").splitlines()

        builder_config = getattr(tokenizer_config, "text_builder", None)
        target = builder_config.get("_target_") if builder_config else None
        if not target:
            raise RuntimeError(
                "training_config.tokenizer.text_builder._target_ must name the "
                "callable that builds tokenizer text."
            )
        logger.info("Building tokenizer text via %s", target)
        built = instantiate(builder_config, _convert_="all")

        if isinstance(built, (str, os.PathLike)):
            path = Path(built)
            if not path.is_file():
                raise RuntimeError(f"Tokenizer text file not found: {path}")
            lines = (line.rstrip("\n") for line in path.open(encoding="utf-8"))
        elif isinstance(built, Iterable):
            lines = (str(text) for text in built)
        else:
            raise RuntimeError(
                "text_builder must return a path or an iterable of strings "
                f"(got {type(built)})."
            )

        sample_size = getattr(tokenizer_config, "sample_size", None)
        texts, seen = _reservoir_sample(
            lines,
            None if sample_size is None else int(sample_size),
            int(getattr(tokenizer_config, "sample_seed", 0)),
        )
        if not texts:
            raise RuntimeError(
                "text_builder returned no text. Check dataset preparation."
            )
        if sample_size is not None and seen > len(texts):
            logger.info(
                "Sampled %d of %d lines (seed %d)",
                len(texts),
                seen,
                int(getattr(tokenizer_config, "sample_seed", 0)),
            )
        train_text_path.parent.mkdir(parents=True, exist_ok=True)
        train_text_path.write_text("\n".join(texts), encoding="utf-8")
        return texts

    def train_tokenizer(self, *args, **kwargs):
        """Train one SentencePiece model, reserving the special symbols.

        Does nothing when the training config has no ``tokenizer`` block, as
        for a checkpoint that brings its own vocabulary.
        """
        self._reject_stage_args("train_tokenizer", args, kwargs)

        if self._tokenizer_config() is None:
            logger.info("No tokenizer block in the training config. Skipping.")
            return
        if self._has_tokenizer():
            logger.info("Tokenizer already exists. Skipping train_tokenizer().")
            return
        start = time.perf_counter()

        tokenizer_config = self.training_config.tokenizer
        symbols = self._special_symbols()
        vocab_size = int(tokenizer_config.vocab_size)
        if vocab_size <= len(symbols):
            raise RuntimeError(
                f"tokenizer.vocab_size ({vocab_size}) must exceed the "
                f"{len(symbols)} reserved symbols, which occupy the vocabulary "
                "before a single piece is learned."
            )

        train_text_path = self._training_text_path()
        texts = self._gather_text(train_text_path)
        output_path = Path(tokenizer_config.save_path)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Training %s vocab_size=%d on %d lines, reserving %d symbols",
            tokenizer_config.model_type,
            vocab_size,
            len(texts),
            len(symbols),
        )
        train_sentencepiece(
            train_text_path,
            output_path,
            vocab_size,
            character_coverage=getattr(tokenizer_config, "character_coverage", 1.0),
            model_type=tokenizer_config.model_type,
            user_defined_symbols=symbols,
            input_sentence_size=int(
                getattr(tokenizer_config, "input_sentence_size", 100000000)
            ),
            shuffle_input_sentence=bool(
                getattr(tokenizer_config, "shuffle_input_sentence", True)
            ),
            train_extremely_large_corpus=bool(
                getattr(tokenizer_config, "train_extremely_large_corpus", False)
            ),
        )
        logger.info(
            "Tokenizer training completed in %.2fs", time.perf_counter() - start
        )
