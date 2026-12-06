"""Phone feature error rate metric utilities."""

from __future__ import annotations

from typing import Dict, Sequence

from espnet3.components.metrics.base_metric import BaseMetric
from espnet3.contract import Field
from espnet3.systems.pr.metrics.scoring_utils import (
    clean_ipa_text,
    get_distance,
    segment_ipa,
)


class PFER(BaseMetric):
    """Compute the phone feature error rate over IPA transcripts.

    PFER is the articulatory-feature edit distance between the hypothesis and
    reference, divided by the number of reference phones. Unlike PER, a
    substitution costs the fraction of phonological features that differ rather
    than a flat 1, so confusing ``s`` with ``z`` is penalized far less than
    confusing it with an unrelated phone. PFER is therefore normally lower than
    PER on the same data, and it separates near-misses from real errors.

    The score is micro-averaged: distances and reference phone counts are pooled
    over the whole test set before dividing. The denominator is the same one PER
    uses, so the two are directly comparable.

    Select it from ``conf/metrics.yaml`` with::

        metrics:
          - metric:
              _target_: espnet3.systems.pr.metrics.pfer.PFER
            inputs:
              ref: dataset:text
              hyp: hyp

    Examples:
        >>> [f.name for f in PFER().inputs]
        ['ref', 'hyp']
    """

    inputs = (Field("ref", "text"), Field("hyp", "text"))
    outputs = (Field("PFER", "number"),)

    def __init__(self) -> None:
        """Initialize the PFER metric's distance/phone-count totals."""
        super().__init__()
        self.add_state("total_distance", 0.0, "sum")
        self.add_state("total_phones", 0, "sum")

    def update(self, *, ref: Sequence[str], hyp: Sequence[str]) -> None:
        """Add the feature-edit distances of one batch to the state.

        Args:
            ref: Reference IPA transcripts, one per utterance.
            hyp: Hypothesis IPA transcripts, aligned with ``ref``.

        Raises:
            RuntimeError: If ``panphon`` is not installed.

        Examples:
            >>> metric = PFER()
            >>> metric.update(ref=["ðɪs"], hyp=["ðɪz"])
        """
        distance = get_distance()
        for ref_text, hyp_text in zip(ref, hyp):
            ref_clean = clean_ipa_text(ref_text)
            hyp_clean = clean_ipa_text(hyp_text)
            # feature_edit_distance segments internally, so it takes the
            # normalized strings while the denominator needs explicit phones.
            self.total_distance += distance.feature_edit_distance(
                hyp_clean, ref_clean
            )
            self.total_phones += len(segment_ipa(ref_clean))

    def compute(self) -> Dict[str, float]:
        """Return the PFER of everything added so far, from the summed totals.

        Returns:
            Dict[str, float]: ``{"PFER": <percentage>}``, rounded to 1 place.

        Raises:
            ValueError: If the references have no phones. A 0.0 PFER would
                otherwise be indistinguishable from "every reference was
                matched exactly," so an unscoreable corpus must be reported
                as an error instead, the same way :meth:`PER.compute` raises
                when nothing was scored.

        Examples:
            >>> metric = PFER()
            >>> metric.update(ref=["ðɪs"], hyp=["ðɪs"])
            >>> metric.compute()
            {'PFER': 0.0}
        """
        if self.total_phones == 0:
            raise ValueError("nothing to score: the references have no phones")
        return {"PFER": round(self.total_distance / self.total_phones * 100, 1)}
