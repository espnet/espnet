"""Equal error rate and minimum DCF.

Source code from:
https://github.com/clovaai/voxceleb_trainer/blob/master/tuneThreshold.py
"""

import math
from operator import itemgetter

import numpy
from sklearn import metrics


def _check_both_classes(labels):
    # EER/minDCF are undefined when every trial is one class: the false
    # rejection (or acceptance) rate would divide by the number of target
    # (or non-target) trials, which is zero.  Say so instead of failing
    # later with a ZeroDivisionError or an all-NaN roc_curve.
    n_target = sum(1 for label in labels if label == 1)
    n_nontarget = sum(1 for label in labels if label == 0)
    if n_target == 0 or n_nontarget == 0:
        raise ValueError(
            "Speaker verification error rates need both target (label 1) "
            f"and non-target (label 0) trials, got {n_target} target and "
            f"{n_nontarget} non-target trials."
        )


def tuneThresholdfromScore(scores, labels, target_fa, target_fr=None):
    """Tune decision thresholds and compute the EER from trial scores.

    Labels must use the 0/1 contract shared with ``ComputeErrorRates``:
    1 for target trials and 0 for non-target trials, with at least one
    trial of each class.  Other encodings (e.g. -1/1) are not accepted.
    """
    _check_both_classes(labels)
    fpr, tpr, thresholds = metrics.roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr

    tunedThreshold = []
    if target_fr:
        for tfr in target_fr:
            idx = numpy.nanargmin(numpy.absolute((tfr - fnr)))
            tunedThreshold.append([thresholds[idx], fpr[idx], fnr[idx]])

    for tfa in target_fa:
        idx = numpy.nanargmin(
            numpy.absolute((tfa - fpr))
        )  # numpy.where(fpr<=tfa)[0][-1]
        tunedThreshold.append([thresholds[idx], fpr[idx], fnr[idx]])

    idxE = numpy.nanargmin(numpy.absolute((fnr - fpr)))
    eer = max(fpr[idxE], fnr[idxE]) * 100

    return (tunedThreshold, eer, fpr, fnr)


# Creates a list of false-negative rates, a list of false-positive rates
# and a list of decision thresholds that give those error-rates.
def ComputeErrorRates(scores, labels):
    # A NaN score sorts unpredictably, so the error rates (and the minDCF
    # derived from them) would silently depend on the trial order.  Reject
    # non-finite scores up front, naming the first offending trial.
    for index, score in enumerate(scores):
        if not math.isfinite(score):
            raise ValueError(
                f"scores[{index}] is not finite: {score!r}. "
                "Speaker verification scores must be finite to compute "
                "error rates."
            )

    # Sort the scores from smallest to largest, and also get the corresponding
    # indexes of the sorted scores.  We will treat the sorted scores as the
    # thresholds at which the the error-rates are evaluated.
    # Validate before sorting/unpacking so empty or single-class input
    # gets the target/non-target count diagnostic instead of an
    # unpacking error.  Labels follow the 0/1 contract documented in
    # tuneThresholdfromScore.
    _check_both_classes(labels)
    sorted_indexes, thresholds = zip(
        *sorted(
            [(index, threshold) for index, threshold in enumerate(scores)],
            key=itemgetter(1),
        )
    )

    labels = [labels[i] for i in sorted_indexes]
    fnrs = []
    fprs = []

    # At the end of this loop, fnrs[i] is the number of errors made by
    # incorrectly rejecting scores less than thresholds[i]. And, fprs[i]
    # is the total number of times that we have correctly accepted scores
    # greater than thresholds[i].
    for i in range(0, len(labels)):
        if i == 0:
            fnrs.append(labels[i])
            fprs.append(1 - labels[i])
        else:
            fnrs.append(fnrs[i - 1] + labels[i])
            fprs.append(fprs[i - 1] + 1 - labels[i])

    fnrs_norm = sum(labels)
    fprs_norm = len(labels) - fnrs_norm

    # Now divide by the total number of false negative errors to
    # obtain the false positive rates across all thresholds
    fnrs = [x / float(fnrs_norm) for x in fnrs]

    # Divide by the total number of corret positives to get the
    # true positive rate.  Subtract these quantities from 1 to
    # get the false positive rates.
    fprs = [1 - x / float(fprs_norm) for x in fprs]

    # Tied scores cannot be separated by any threshold, so only the last
    # position of each run of equal scores is an achievable operating point.
    # Keeping the positions inside a run would let the minDCF depend on the
    # order of the trials.
    keep = [
        i
        for i in range(len(thresholds))
        if i == len(thresholds) - 1 or thresholds[i + 1] != thresholds[i]
    ]
    fnrs = [fnrs[i] for i in keep]
    fprs = [fprs[i] for i in keep]
    thresholds = tuple(thresholds[i] for i in keep)
    return fnrs, fprs, thresholds


# Computes the minimum of the detection cost function.  The comments refer to
# equations in Section 3 of the NIST 2016 Speaker Recognition Evaluation Plan.
def ComputeMinDcf(fnrs, fprs, thresholds, p_target, c_miss, c_fa):
    min_c_det = float("inf")
    min_c_det_threshold = thresholds[0]
    for i in range(0, len(fnrs)):
        # See Equation (2).  it is a weighted sum of false negative
        # and false positive errors.
        c_det = c_miss * fnrs[i] * p_target + c_fa * fprs[i] * (1 - p_target)
        if c_det < min_c_det:
            min_c_det = c_det
            min_c_det_threshold = thresholds[i]
    # See Equations (3) and (4).  Now we normalize the cost.
    c_def = min(c_miss * p_target, c_fa * (1 - p_target))
    min_dcf = min_c_det / c_def
    return min_dcf, min_c_det_threshold
