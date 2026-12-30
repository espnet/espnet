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


def enumerate_tdt_paths(blank, label, duration, durations, frames, labels):
    """Value and arc posteriors of one TDT utterance by listing every path.

    Args:
        blank: Blank log-probabilities. (T, U + 1)
        label: Label log-probabilities. (T, U)
        duration: Duration log-probabilities. (T, U + 1, D)
        durations: Frames that each duration advances.
        frames: Frames of the utterance.
        labels: Labels of the utterance.

    Returns:
        Log-likelihood and the gradients of ``blank``, ``label`` and
        ``duration``.

    """
    arrays = [x.double().cpu().numpy() for x in (blank, label, duration)]
    blank, label, duration = arrays

    def walk(t, u):
        if t == frames and u == labels:
            yield 0.0, []
        if t >= frames:
            return
        for d, step in enumerate(durations):
            if t + step > frames:
                continue
            arcs = []
            if step > 0:  # a blank must advance
                arcs.append((0, (t, u), blank[t, u], u))
            if u < labels:
                arcs.append((1, (t, u), label[t, u], u + 1))
            for kind, position, score, next_u in arcs:
                used = [(kind, position), (2, (t, u, d))]
                for rest, path in walk(t + step, next_u):
                    yield score + duration[t, u, d] + rest, used + path

    paths = list(walk(0, 0))
    gradients = [np.zeros_like(x) for x in arrays]
    if not paths:
        return float("-inf"), *gradients
    total = np.logaddexp.reduce([score for score, _ in paths])
    for score, path in paths:
        for kind, position in path:
            gradients[kind][position] += np.exp(score - total)
    return total, *gradients
