import pytest

from espnet2.utils.eer import ComputeErrorRates, ComputeMinDcf, tuneThresholdfromScore


@pytest.mark.parametrize(
    "scores, labels",
    [
        ([0.1, 0.9], [1, 1]),
        ([0.1, 0.9], [0, 0]),
        ([], []),
    ],
)
def test_error_rates_need_both_classes(scores, labels):
    with pytest.raises(ValueError, match="both target"):
        ComputeErrorRates(scores, labels)
    with pytest.raises(ValueError, match="both target"):
        tuneThresholdfromScore(scores, labels, [1, 0.1])


@pytest.mark.parametrize(
    "scores, labels, eer",
    [([0.0, 1.0], [0, 1], 0.0), ([0.7, 0.2, 0.9, 0.3], [0, 1, 0, 1], 100.0)],
)
def test_eer_computation(scores, labels, eer):
    results = tuneThresholdfromScore(scores, labels, [1, 0.1])
    eer_est = results[1]

    fnrs, fprs, thresholds = ComputeErrorRates(scores, labels)

    p_trg, c_miss, c_fa = 0.05, 1, 1
    mindcf, _ = ComputeMinDcf(fnrs, fprs, thresholds, p_trg, c_miss, c_fa)
    assert eer_est == eer, (eer_est, eer)


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf")])
def test_compute_error_rates_rejects_non_finite_scores(bad_score):
    scores = [0.5, bad_score, 0.2, 0.1]
    labels = [1, 0, 1, 0]
    with pytest.raises(ValueError, match=r"scores\[1\] is not finite"):
        ComputeErrorRates(scores, labels)
