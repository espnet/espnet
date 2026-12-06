"""Phone error rate metric utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

try:
    import jiwer
except ImportError:
    jiwer = None

from espnet3.components.metrics.base_metric import BaseMetric
from espnet3.contract import Field
from espnet3.systems.pr.metrics.scoring_utils import clean_ipa_text, segment_ipa


class PER(BaseMetric):
    """Compute the phone error rate over IPA transcripts.

    PER is the edit distance between the hypothesis and reference phone
    sequences, divided by the number of reference phones. The score is
    micro-averaged: errors and reference phones are pooled over the whole test
    set before dividing, so long utterances weigh more than short ones.

    Both sides are normalized with
    :func:`espnet3.systems.pr.metrics.scoring_utils.clean_ipa_text` and split
    with :func:`~espnet3.systems.pr.metrics.scoring_utils.segment_ipa`, so a
    reference written as space-separated phones and a hypothesis written as one
    concatenated string are scored on the same units.

    Select it from ``conf/metrics.yaml`` with::

        metrics:
          - metric:
              _target_: espnet3.systems.pr.metrics.per.PER
            inputs:
              ref: dataset:text
              hyp: hyp

    Examples:
        >>> [f.name for f in PER().inputs]
        ['ref', 'hyp']
    """

    inputs = (Field("ref", "text"), Field("hyp", "text"))
    outputs = (Field("PER", "number"),)

    def __init__(self) -> None:
        """Initialize the PER metric's error counts."""
        super().__init__()
        self.add_state("hits", 0, "sum")
        self.add_state("substitutions", 0, "sum")
        self.add_state("deletions", 0, "sum")
        self.add_state("insertions", 0, "sum")
        self._alignments: List[str] = []

    def reset(self) -> None:
        """Reset the counts and drop alignment text from an unfinished run."""
        super().reset()
        self._alignments = []

    def _tokenize(self, text: str) -> str:
        """Normalize, split into phones, and join with spaces.

        Args:
            text: Raw IPA transcript.

        Returns:
            Space-joined phones, or a placeholder when nothing is recognizable,
            because jiwer rejects empty references.
        """
        phones = segment_ipa(clean_ipa_text(text))
        return " ".join(phones) if phones else "."

    def _ensure_jiwer(self) -> None:
        """Raise an error if the optional jiwer dependency is missing.

        Raises:
            RuntimeError: If ``jiwer`` is not installed.
        """
        if jiwer is None:
            raise RuntimeError(
                "jiwer is required to compute PER. "
                "Please install it with `pip install espnet[asr]`."
            )

    def update(self, *, ref: Sequence[str], hyp: Sequence[str]) -> None:
        """Add the phone error counts of one batch to the state.

        Args:
            ref: Reference IPA transcripts, one per utterance.
            hyp: Hypothesis IPA transcripts, aligned with ``ref``.

        Raises:
            RuntimeError: If ``jiwer`` is not installed.

        Examples:
            >>> metric = PER()
            >>> metric.update(ref=["ðɪs"], hyp=["ðɪz"])
        """
        self._ensure_jiwer()
        if not ref:
            return
        refs = [self._tokenize(r) for r in ref]
        hyps = [self._tokenize(h) for h in hyp]
        out = jiwer.process_words(refs, hyps)
        self.hits += out.hits
        self.substitutions += out.substitutions
        self.deletions += out.deletions
        self.insertions += out.insertions
        if self.collect_artifacts:
            self._alignments.append(jiwer.visualize_alignment(out, show_measures=False))

    def compute(self) -> Dict[str, float]:
        """Return the PER of everything added so far, from the summed counts.

        Returns:
            Dict[str, float]: ``{"PER": <percentage>}``, rounded to 1 place.

        Raises:
            ValueError: If the references have no phones.

        Examples:
            >>> metric = PER()
            >>> metric.update(ref=["ðɪs"], hyp=["ðɪz"])
            >>> metric.compute()
            {'PER': 33.3}
        """
        n = self.hits + self.substitutions + self.deletions
        if n == 0:
            raise ValueError("nothing to score: the references have no phones")
        errors = self.substitutions + self.deletions + self.insertions
        return {"PER": round(100 * errors / n, 1)}

    def write_artifacts(self, test_dir: Path) -> None:
        """Write the alignments kept by ``update`` to ``test_dir/per_alignment``.

        Args:
            test_dir: The test set's output directory, already created.

        Examples:
            >>> metric.write_artifacts(Path("infer/test"))
        """
        (test_dir / "per_alignment").write_text(
            "".join(self._alignments), encoding="utf-8"
        )
        self._alignments = []
