"""CER, WER and TER for OWSM, the three rates ``egs2/TEMPLATE/s2t1/s2t.sh`` reports.

Stage 13 of ``s2t.sh`` is the whole of OWSM's evaluation: it tokenizes to
char, word and BPE and runs sclite over each, giving ``cer``, ``wer`` and
``ter``. :class:`CER`, :class:`WER` and :class:`TER` reproduce it with jiwer in
place of sclite, scoring every row: ``s2t.sh`` does not split by task, so a
translation is scored against its translation as if it were a transcript.

There is no BLEU, because ``s2t.sh`` computes none and no owsm recipe adds one.

Two preprocessing details are reproduced because they change the numbers:

* Tags are removed from both sides, using the recipe's own ``nlsyms``
  inventory so that only symbols the data can contain are stripped. ``s2t.sh``
  asks for this and cannot achieve it on OWSM text.

* No text cleaner by default. ``ref_cleaner`` and ``hyp_cleaner`` are separate
  in ``s2t.sh`` and both default to ``none``. ``egs2/owsm_v3/s2t1/run.sh:18``
  carries ``# --cleaner whisper_en --hyp_cleaner whisper_en`` commented out;
  pass ``ref_cleaner: [whisper_en]`` to turn it on.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Dict, Iterable, List, Sequence

try:
    import jiwer
except ImportError:
    jiwer = None

from espnet2.text.cleaner import TextCleaner
from espnet2.text.sentencepiece_tokenizer import SentencepiecesTokenizer
from espnet3.components.metrics.base_metric import BaseMetric
from espnet3.contract import Field
from espnet3.systems.esp2_s2t.metrics.tag_utils import configured_pattern, strip_tags


class BaseErrorRate(BaseMetric):
    """Error rate over every row, tags removed from both sides.

    Subclasses set ``name`` (the output key and the alignment file stem),
    ``unit`` (for the empty-reference error) and ``_process`` (the jiwer
    function), and may override :meth:`_prepare`.
    """

    inputs = (Field("ref", "text"), Field("hyp", "text"))
    name: ClassVar[str]
    unit: ClassVar[str]

    def __init__(
        self,
        nlsyms: Any = None,
        ref_cleaner: Iterable[str] | None = None,
        hyp_cleaner: Iterable[str] | None = None,
        remove_tags: bool = True,
    ) -> None:
        """Initialize the metric.

        Args:
            nlsyms: The recipe's OWSM symbols -- the same hydra callable, file
                or list that ``tokenizer.nlsyms`` names. Required unless
                ``remove_tags`` is False.
            ref_cleaner: TextCleaner types for the reference, as s2t.sh's
                ``--cleaner``.
            hyp_cleaner: TextCleaner types for the hypothesis, as s2t.sh's
                ``--hyp_cleaner``. Separate because s2t.sh keeps them separate.
            remove_tags: Strip OWSM tags from both sides, so they are
                comparable. On by default; False reproduces s2t.sh, whose own
                removal does not work on OWSM text.
        """
        self.pattern = configured_pattern(nlsyms, remove_tags)
        self.ref_cleaner = TextCleaner(ref_cleaner)
        self.hyp_cleaner = TextCleaner(hyp_cleaner)
        super().__init__()
        self.add_state("hits", 0, "sum")
        self.add_state("substitutions", 0, "sum")
        self.add_state("deletions", 0, "sum")
        self.add_state("insertions", 0, "sum")
        self._alignments: List[str] = []

    @staticmethod
    def _process(refs: List[str], hyps: List[str]):
        """Align ``refs`` with ``hyps`` and return jiwer's counts."""
        raise NotImplementedError

    def reset(self) -> None:
        """Reset the counts and drop alignment text from an unfinished run."""
        super().reset()
        self._alignments = []

    def _clean(self, text: str, cleaner: TextCleaner) -> str:
        """Strip the tags and clean; ``""`` when nothing is left."""
        if self.pattern is not None:
            text = strip_tags(text, self.pattern)
        return cleaner(text).strip()

    def _prepare(self, text: str, cleaner: TextCleaner) -> str:
        """Keep tag-only lines empty so they contribute no reference units."""
        return self._clean(text, cleaner)

    def update(self, *, ref: Sequence[str], hyp: Sequence[str]) -> None:
        """Add the error counts of one batch to the state.

        Args:
            ref: Reference texts, one per utterance.
            hyp: Hypothesis texts, aligned with ``ref``.

        Raises:
            RuntimeError: If ``jiwer`` is not installed.

        Examples:
            >>> metric = WER(remove_tags=False)
            >>> metric.update(ref=["a b c"], hyp=["a x c"])
        """
        if jiwer is None:
            raise RuntimeError(
                f"jiwer is required to compute {self.name}. "
                "Please install it with `pip install espnet[s2t]`."
            )
        if not ref:
            return
        out = self._process(
            [self._prepare(r, self.ref_cleaner) for r in ref],
            [self._prepare(h, self.hyp_cleaner) for h in hyp],
        )
        self.hits += out.hits
        self.substitutions += out.substitutions
        self.deletions += out.deletions
        self.insertions += out.insertions
        if self.collect_artifacts:
            self._alignments.append(jiwer.visualize_alignment(out, show_measures=False))

    def compute(self) -> Dict[str, float]:
        """Return the rate of everything added so far, from the summed counts.

        Returns:
            Dict[str, float]: ``{name: <percentage>}``, rounded to 2 places.

        Raises:
            ValueError: If the references are empty.

        Examples:
            >>> metric = WER(remove_tags=False)
            >>> metric.update(ref=["a b c"], hyp=["a x c"])
            >>> metric.compute()
            {'WER': 33.33}
        """
        n = self.hits + self.substitutions + self.deletions
        if n == 0:
            raise ValueError(
                f"nothing to score: the references have no {self.unit} "
                f"(insertions={self.insertions})"
            )
        errors = self.substitutions + self.deletions + self.insertions
        return {self.name: round(100 * errors / n, 2)}

    def write_artifacts(self, test_dir: Path) -> None:
        """Write the kept alignments to ``test_dir/<name>_alignment``.

        The file holds only the rows seen by the ``__call__`` that wrote it,
        then one summary line from the summed counts; the kept text is cleared
        afterwards.

        Args:
            test_dir: The test set's output directory, already created.
        """
        n = self.hits + self.substitutions + self.deletions
        errors = self.substitutions + self.deletions + self.insertions
        rate = 100 * errors / n if n else 0.0
        summary = (
            f"\n{self.name}: {rate:.2f} (hits={self.hits}, "
            f"substitutions={self.substitutions}, deletions={self.deletions}, "
            f"insertions={self.insertions})\n"
        )
        (test_dir / f"{self.name.lower()}_alignment").write_text(
            "".join(self._alignments) + summary, encoding="utf-8"
        )
        self._alignments = []


class CER(BaseErrorRate):
    """Character error rate, ``s2t.sh``'s ``--token_type char`` pass.

    A space is one of the characters counted, which is what espnet2's
    ``CharTokenizer`` means by its ``<space>`` token: dropping spaces instead
    would score "thequick fox" against "the quick fox" as a perfect match.

    Examples:
        >>> metric = CER(remove_tags=False)
        >>> metric.update(ref=["abc"], hyp=["axc"])
        >>> metric.compute()
        {'CER': 33.33}
    """

    name = "CER"
    unit = "characters"
    outputs = (Field("CER", "number"),)

    @staticmethod
    def _process(refs, hyps):
        return jiwer.process_characters(refs, hyps)


class WER(BaseErrorRate):
    """Word error rate, ``s2t.sh``'s ``--token_type word`` pass.

    Examples:
        >>> [f.name for f in WER.inputs]
        ['ref', 'hyp']
    """

    name = "WER"
    unit = "words"
    outputs = (Field("WER", "number"),)

    @staticmethod
    def _process(refs, hyps):
        return jiwer.process_words(refs, hyps)


class TER(BaseErrorRate):
    """Token error rate over BPE pieces, ``s2t.sh``'s ``--token_type bpe`` pass.

    Not sacreBLEU's TER (translation edit rate), which
    ``espnet3/systems/esp2_st`` reports under the same name. s2t.sh's ``ter``
    is an error rate over the model's own subword units: both sides are
    tokenized with the recipe's SentencePiece model and then scored like WER.

    s2t.sh cannot remove non-linguistic symbols in its BPE pass even in
    principle -- ``build_tokenizer.py:38-40`` raises for ``token_type=bpe`` --
    so its reference keeps the tags, which tokenize as single pieces because
    they are the tokenizer's ``user_defined_symbols``. Here they are stripped
    before tokenizing, as for the other two rates.
    """

    name = "TER"
    unit = "tokens"
    outputs = (Field("TER", "number"),)

    def __init__(self, bpemodel: str | Path, **kwargs: Any) -> None:
        """Initialize the TER metric.

        Args:
            bpemodel: Path to the SentencePiece model the recipe trained; it
                has to match the training config's ``tokenizer.save_path`` and
                ``model_type``.
            **kwargs: ``nlsyms``, ``ref_cleaner``, ``hyp_cleaner`` and
                ``remove_tags``, as for :class:`WER`.
        """
        self.tokenizer = SentencepiecesTokenizer(bpemodel)
        super().__init__(**kwargs)

    def _prepare(self, text: str, cleaner: TextCleaner) -> str:
        """Return the pieces space-joined for jiwer."""
        cleaned = self._clean(text, cleaner)
        tokens = self.tokenizer.text2tokens(cleaned) if cleaned else []
        return " ".join(tokens)

    @staticmethod
    def _process(refs, hyps):
        return jiwer.process_words(refs, hyps)
