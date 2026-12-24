"""Losses of the transducer system, checked against path enumeration."""

import math
import warnings

import pytest
import torch

from espnet3.systems.transducer.src.losses.base import LossInput
from espnet3.systems.transducer.src.losses.rnnt import rnnt_loss
from espnet3.systems.transducer.src.losses.tdt import TDTLoss

VOCAB = 4


def _enumerate(token, duration, durations, targets, frames):
    """Sum every alignment explicitly. token: (T, U+1, V), duration: (T, U+1, D)."""

    def paths(t, u):
        if t == frames and u == len(targets):
            return [0.0]
        if t >= frames:
            return []
        found = []
        for i, d in enumerate(durations):
            if t + d > frames:
                continue
            moves = []
            if d > 0:
                moves.append((token[t, u, 0], u))
            if u < len(targets):
                moves.append((token[t, u, targets[u]], u + 1))
            for log_prob, next_u in moves:
                emit = float(log_prob + duration[t, u, i])
                found += [emit + rest for rest in paths(t + d, next_u)]
        return found

    return -torch.tensor(paths(0, 0), dtype=torch.float64).logsumexp(0).item()


def _rnnt_enumerate(log_probs, targets, frames):
    def paths(t, u):
        if t == frames:
            return [0.0] if u == len(targets) else []
        found = [float(log_probs[t, u, 0]) + rest for rest in paths(t + 1, u)]
        if u < len(targets):
            emit = float(log_probs[t, u, targets[u]])
            found += [emit + rest for rest in paths(t, u + 1)]
        return found

    return -torch.tensor(paths(0, 0), dtype=torch.float64).logsumexp(0).item()


def _batch(outputs):
    """Two utterances of different lengths, padded."""
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 4, outputs, requires_grad=True)
    targets = torch.tensor([[1, 2, 3], [3, 0, 0]])
    return logits, targets, torch.tensor([5, 3]), torch.tensor([3, 1])


def test_rnnt_loss_matches_enumeration():
    logits, targets, frames, labels = _batch(VOCAB)
    loss = rnnt_loss(logits, targets, frames, labels)
    log_probs = logits.detach().log_softmax(-1)
    for b in range(2):
        expected = _rnnt_enumerate(
            log_probs[b], targets[b, : labels[b]].tolist(), int(frames[b])
        )
        assert math.isclose(loss[b].item(), expected, rel_tol=1e-5)
    loss.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_rnnt_loss_matches_torchaudio():
    functional = pytest.importorskip("torchaudio").functional
    if not hasattr(functional, "rnnt_loss"):
        pytest.skip("torchaudio has no rnnt_loss")
    logits, targets, frames, labels = _batch(VOCAB)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = functional.rnnt_loss(
            logits,
            targets.int(),
            frames.int(),
            labels.int(),
            blank=0,
            reduction="none",
        )
    actual = rnnt_loss(logits, targets, frames, labels)
    torch.testing.assert_close(actual.float(), expected)
    grad = torch.autograd.grad(actual.sum(), logits)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected.sum(), logits)[0])


@pytest.mark.parametrize("durations", [[0, 1, 2], [1], [1, 3], [0, 1, 2, 4]])
def test_tdt_loss_matches_enumeration(durations):
    logits, targets, frames, labels = _batch(VOCAB + len(durations))
    loss_module = TDTLoss(durations=durations, sigma=0.05).eval()
    inputs = LossInput(None, frames, targets, labels, lambda: logits, VOCAB)
    loss = loss_module(inputs)

    token = logits.detach()[..., :VOCAB].log_softmax(-1)
    duration = logits.detach()[..., VOCAB:].log_softmax(-1)
    expected = [
        _enumerate(
            token[b],
            duration[b],
            durations,
            targets[b, : labels[b]].tolist(),
            int(frames[b]),
        )
        for b in range(2)
    ]
    assert math.isclose(loss.item(), sum(expected) / 2, rel_tol=1e-5)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_tdt_under_normalization_only_in_training():
    logits, targets, frames, labels = _batch(VOCAB + 2)
    inputs = LossInput(None, frames, targets, labels, lambda: logits, VOCAB)
    loss = TDTLoss(durations=[0, 1], sigma=0.5)
    assert loss.train()(inputs) > loss.eval()(inputs)


def test_tdt_omega_uses_rnnt_loss_in_training():
    logits, targets, frames, labels = _batch(VOCAB + 2)
    inputs = LossInput(None, frames, targets, labels, lambda: logits, VOCAB)
    expected = rnnt_loss(logits[..., :VOCAB], targets, frames, labels).mean()
    loss = TDTLoss(durations=[0, 1], omega=1.0).train()
    torch.testing.assert_close(loss(inputs), expected)


@pytest.mark.parametrize(
    "kwargs",
    [dict(durations=[0, 2]), dict(durations=[1, 1]), dict(omega=2.0)],
)
def test_tdt_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        TDTLoss(**kwargs)
