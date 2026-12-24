"""RNN-T lattice by plain loops, as the ground truth of the tests."""

import numpy as np


def exact(blank, label, frames, labels):
    """Value and arc posteriors of one utterance by plain loops in float64.

    Written without the tricks of the implementations: ``-inf`` is a real
    impossible transition here.
    """
    blank, label = blank.double().cpu().numpy(), label.double().cpu().numpy()
    minus_inf = float("-inf")
    alpha = np.full((frames + 1, labels + 1), minus_inf)
    beta = np.full((frames + 1, labels + 2), minus_inf)
    alpha[0, 0] = 0.0
    beta[frames, labels] = 0.0
    with np.errstate(invalid="ignore"):
        for t in range(frames + 1):
            for u in range(labels + 1):
                if t > 0:
                    step = alpha[t - 1, u] + blank[t - 1, u]
                    alpha[t, u] = np.logaddexp(alpha[t, u], step)
                if u > 0 and t < frames:
                    step = alpha[t, u - 1] + label[t, u - 1]
                    alpha[t, u] = np.logaddexp(alpha[t, u], step)
        for t in reversed(range(frames)):
            for u in reversed(range(labels + 1)):
                beta[t, u] = beta[t + 1, u] + blank[t, u]
                if u < labels:
                    step = beta[t, u + 1] + label[t, u]
                    beta[t, u] = np.logaddexp(beta[t, u], step)
        total = alpha[frames, labels]
        blank_grad, label_grad = np.zeros_like(blank), np.zeros_like(label)
        if total > minus_inf:
            used = alpha[:frames, :] + blank[:frames, : labels + 1]
            blank_grad[:frames, : labels + 1] = np.exp(
                used + beta[1:, : labels + 1] - total
            )
            used = alpha[:frames, :labels] + label[:frames, :labels]
            label_grad[:frames, :labels] = np.exp(
                used + beta[:frames, 1 : labels + 1] - total
            )
    return total, np.nan_to_num(blank_grad), np.nan_to_num(label_grad)
