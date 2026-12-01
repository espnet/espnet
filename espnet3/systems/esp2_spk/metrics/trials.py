"""Trial scoring shared by the verification metrics and validation callback.

The helpers here turn a list of scored trials into EER, minDCF and score
statistics. :class:`TrialBase` keeps those trials as :class:`BaseMetric`
state, so the ``measure`` stage (one process, SCP files) and the validation
callback (many ranks, tensors) accumulate and reduce them the same way: each
rank calls :meth:`~BaseMetric.update`, the callback gathers every rank's
:meth:`~BaseMetric.state`, and :meth:`~BaseMetric.merge_states` concatenates
them before :meth:`~BaseMetric.compute`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from espnet2.utils.eer import ComputeErrorRates, ComputeMinDcf, tuneThresholdfromScore
from espnet3.components.metrics.base_metric import BaseMetric
from espnet3.contract import Field


def compute_eer(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Compute the equal error rate of a set of scored trials.

    Args:
        scores: Similarity score of each trial. Higher means more likely to be
            the same speaker.
        labels: ``1`` for target trials and ``0`` for nontarget trials.

    Returns:
        Equal error rate in percent.

    Examples:
        >>> round(compute_eer([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 3)
        0.0
    """
    _, eer, _, _ = tuneThresholdfromScore(np.asarray(scores), np.asarray(labels), [1])
    return float(eer)


def compute_min_dcf(
    scores: Sequence[float],
    labels: Sequence[int],
    p_target: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> float:
    """Compute the normalized minimum detection cost of a set of trials.

    Args:
        scores: Similarity score of each trial.
        labels: ``1`` for target trials and ``0`` for nontarget trials.
        p_target: Prior probability of a target trial.
        c_miss: Cost of a missed detection.
        c_fa: Cost of a false alarm.

    Returns:
        Minimum detection cost normalized by the cost of the best trivial
        system, following the NIST SRE definition.

    Examples:
        >>> round(compute_min_dcf([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 3)
        0.0
    """
    fnrs, fprs, thresholds = ComputeErrorRates(list(scores), list(labels))
    min_dcf, _ = ComputeMinDcf(fnrs, fprs, thresholds, p_target, c_miss, c_fa)
    return float(min_dcf)


def score_statistics(
    scores: Sequence[float], labels: Sequence[int]
) -> Tuple[float, float, float, float]:
    """Return the mean and standard deviation of target and nontarget scores.

    Well separated distributions are the first thing to look at when a run
    produces an unexpected EER, so recipes report them next to the metric.

    Args:
        scores: Similarity score of each trial.
        labels: ``1`` for target trials and ``0`` for nontarget trials.

    Returns:
        ``(target_mean, target_std, nontarget_mean, nontarget_std)``.

    Examples:
        >>> score_statistics([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0])
        (1.0, 0.0, 0.0, 0.0)
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    target = scores[labels == 1]
    nontarget = scores[labels == 0]
    return (
        float(np.mean(target)),
        float(np.std(target)),
        float(np.mean(nontarget)),
        float(np.std(nontarget)),
    )


class TrialBase(BaseMetric):
    """Collect every trial's label and score, for a metric over all of them.

    EER and minDCF are not sums over trials: each needs the whole score
    distribution at once, so ``update`` only keeps the trials (two ``"cat"``
    states) and the subclass's ``compute`` reads :attr:`labels` and
    :attr:`scores`. Two subclasses loaded with the same state score the same
    trials, which is how the validation callback computes both metrics from
    one gathered list.

    Inputs, bound in ``metrics.yaml``::

        inputs:
          label: dataset:spk_labels   # 1 for a target trial, 0 for nontarget
          score: score                # the inference output

    Both are numbers, but ``measure`` hands a metric its SCP values as
    strings, so :meth:`__call__` parses them before :meth:`update`, which
    checks them as the ``number`` kind like every other caller's.

    Examples:
        Accumulating trials in a training callback, then scoring them:

        >>> from espnet3.systems.esp2_spk.metrics.eer import EER
        >>> metric = EER()
        >>> metric.update(label=[1, 0], score=[0.9, 0.1])
        >>> metric.update(label=[1, 0], score=[0.7, 0.3])
        >>> metric.compute()
        {'EER': 0.0}

        Merging the trials of two ranks:

        >>> merged = metric.merge_states([rank0.state(), rank1.state()])
        >>> metric.load_state(merged)
    """

    inputs = (Field("label", "number"), Field("score", "number"))

    def __init__(self) -> None:
        """Register the trial states and check the declaration."""
        super().__init__()
        self.add_state("labels", [], "cat")
        self.add_state("scores", [], "cat")

    def update(self, *, label: Sequence[int], score: Sequence[float]) -> None:
        """Keep a chunk of trials.

        Args:
            label: ``1`` for target trials and ``0`` for nontarget trials.
            score: Similarity score of each trial, aligned with ``label``.
        """
        self.labels.extend(int(x) for x in label)
        self.scores.extend(float(x) for x in score)

    def __call__(
        self, data: Dict[str, Path], test_name: str, output_dir: Optional[Path] = None
    ) -> Dict[str, float]:
        """Score one test set, parsing the SCP strings into numbers first.

        Args:
            data: ``{"label": <scp>, "score": <scp>}``, aligned by trial.
            test_name: Test set name, the artifact subdirectory.
            output_dir: Root directory for artifacts; ``None`` writes none.

        Returns:
            What :meth:`compute` returns.

        Examples:
            >>> EER()({"label": label_scp, "score": score_scp}, "vox1_o")
            {'EER': 0.739}
        """
        self.reset()
        self.collect_artifacts = output_dir is not None
        try:
            labels: List[int] = []
            scores: List[float] = []
            for _, row in self.iter_inputs(data, "label", "score"):
                labels.append(int(row["label"]))
                scores.append(float(row["score"]))
            self.update(label=labels, score=scores)
            result = self.compute()
            if output_dir is not None:
                test_dir = Path(output_dir) / test_name
                test_dir.mkdir(parents=True, exist_ok=True)
                self.write_artifacts(test_dir)
            return result
        finally:
            self.collect_artifacts = False
