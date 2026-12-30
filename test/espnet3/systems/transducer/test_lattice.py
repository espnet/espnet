"""Tests of the reference lattice against plain loops, and of the positions."""

import numpy as np
import pytest
import torch

from espnet3.systems.transducer.src.kernels import LOG_ZERO
from espnet3.systems.transducer.src.losses.joint import list_valid_positions
from espnet3.systems.transducer.src.losses.pruned import list_band_positions
from test.espnet3.systems.transducer._exact import exact
from test.espnet3.systems.transducer._reference import (
    chain_within_frame,
    compute_banded_log_likelihood,
    compute_lattice_log_likelihood,
    is_closed_form_safe,
)


def _rnnt(blank, label, frames, labels):
    blank = blank.clone().requires_grad_()
    label = label.clone().requires_grad_()
    value = compute_lattice_log_likelihood(
        torch.stack([torch.full_like(blank, LOG_ZERO), blank], dim=-1),
        torch.stack([label, torch.full_like(label, LOG_ZERO)], dim=-1),
        (0, 1),
        frames,
        labels,
    )
    return value.detach(), *torch.autograd.grad(value.sum(), (blank, label))


def _inputs(seed, frames=(9, 1, 7, 3), labels=(6, 6, 0, 5)):
    generator = torch.Generator().manual_seed(seed)
    shape = (len(frames), max(frames), max(labels) + 1)
    blank = -torch.rand(shape, generator=generator) * 3
    label = -torch.rand(shape, generator=generator)[:, :, :-1] * 3
    return blank, label, torch.tensor(frames), torch.tensor(labels), generator


def _assert_exact(results, blank, label, frames, labels):
    got, blank_grad, label_grad = results
    for b in range(len(frames)):
        exact_blank, exact_label = blank[b].clone(), label[b].clone()
        exact_blank[exact_blank <= LOG_ZERO] = float("-inf")
        exact_label[exact_label <= LOG_ZERO] = float("-inf")
        want, want_blank, want_label = exact(
            exact_blank, exact_label, int(frames[b]), int(labels[b])
        )
        if want == float("-inf"):
            assert got[b] < -1e29
            continue  # gradients of an utterance with no path are not defined
        assert got[b].item() == pytest.approx(want, abs=1e-6)
        np.testing.assert_allclose(blank_grad[b].numpy(), want_blank, atol=1e-6)
        np.testing.assert_allclose(label_grad[b].numpy(), want_label, atol=1e-6)


@pytest.mark.parametrize("value", [float("-inf"), -1e30, -1e35, -1e6])
@pytest.mark.parametrize("seed", range(4))
def test_impossible_transitions(seed, value):
    """A label of probability zero must not disturb the other paths."""
    blank, label, frames, labels, generator = _inputs(seed)
    blank[torch.rand(blank.shape, generator=generator) < 0.1] = value
    label[torch.rand(label.shape, generator=generator) < 0.1] = value
    if value == -1e6:  # tiny but possible: float32 inputs would round it
        blank, label = blank.double(), label.double()
    _assert_exact(_rnnt(blank, label, frames, labels), blank, label, frames, labels)


def test_one_impossible_label_keeps_gradients_below_one():
    blank, label, frames, labels, _ = _inputs(0, frames=(6, 6), labels=(4, 4))
    label[0, 2, 1] = -1e30
    results = _rnnt(blank, label, frames, labels)
    _assert_exact(results, blank, label, frames, labels)
    assert results[1].max() <= 1 + 1e-6 and results[2].max() <= 1 + 1e-6


def test_nan_stays_nan():
    blank, label, frames, labels, _ = _inputs(0, frames=(6, 6), labels=(4, 4))
    label[0, 2, 1] = float("nan")
    value = _rnnt(blank, label, frames, labels)[0]
    assert value[0].isnan() and value[1].isfinite()


@pytest.mark.parametrize("size", [1, 2, 3, 4, 5, 8, 9, 33])
def test_both_forms_of_the_chain_agree(size):
    generator = torch.Generator().manual_seed(size)
    arrival = -torch.rand(3, size, generator=generator, dtype=torch.double) * 5
    weight = -torch.rand(3, size - 1, generator=generator, dtype=torch.double) * 5
    torch.testing.assert_close(
        chain_within_frame(arrival, weight, closed_form=False),
        chain_within_frame(arrival, weight, closed_form=True),
    )


@pytest.mark.parametrize("value", [float("-inf"), -1e30])
def test_band_with_an_impossible_label(value):
    """A band as wide as the lattice is the whole lattice."""
    blank, label, frames, labels, _ = _inputs(1, frames=(6, 6), labels=(4, 4))
    label[0, 2, 1] = value
    blank[1, 3, 2] = value
    # The band holds a label weight for the last position as well.
    banded = compute_banded_log_likelihood(
        blank,
        torch.nn.functional.pad(label, (0, 1)),
        torch.zeros(2, 6, dtype=torch.long),
        frames,
        labels,
    )
    for b in range(2):
        exact_blank, exact_label = blank[b].clone(), label[b].clone()
        exact_blank[exact_blank <= LOG_ZERO] = float("-inf")
        exact_label[exact_label <= LOG_ZERO] = float("-inf")
        want = exact(exact_blank, exact_label, 6, 4)[0]
        assert banded[b].item() == pytest.approx(want, abs=1e-6)


def test_closed_form_is_refused_for_weights_that_lose_precision():
    assert is_closed_form_safe(torch.full((2, 5), -3.0))
    assert is_closed_form_safe(torch.zeros(2, 0))
    assert not is_closed_form_safe(torch.tensor([[-1.0, LOG_ZERO]]))
    assert not is_closed_form_safe(torch.tensor([[-1.0, float("-inf")]]))
    assert not is_closed_form_safe(torch.tensor([[-1.0, float("nan")]]))


def test_lattice_rejects_inconsistent_shapes():
    blank, label, frames, labels, _ = _inputs(0)
    with pytest.raises(ValueError, match="does not match"):
        compute_lattice_log_likelihood(
            blank[..., None], label[:, :, :-1, None], (1,), frames, labels
        )
    with pytest.raises(ValueError, match="Invalid durations"):
        compute_lattice_log_likelihood(
            blank[..., None], label[..., None], (0, 1), frames, labels
        )


def test_valid_positions_follow_the_lengths():
    b, t, u = list_valid_positions(torch.tensor([2, 1]), torch.tensor([1, 0]), 2, 2)
    got = sorted(zip(b.tolist(), t.tolist(), u.tolist()))
    assert got == [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0)]


def test_band_positions_stay_inside_the_utterance():
    starts = torch.tensor([[0, 1, 2], [0, 0, 0]])
    b, t, u = list_band_positions(
        starts, 2, torch.tensor([3, 1]), torch.tensor([3, 0]), positions=4
    )
    got = sorted(zip(b.tolist(), t.tolist(), u.tolist()))
    # Utterance 1 has one frame and no label: only its first state.
    assert got == [
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 1),
        (0, 1, 2),
        (0, 2, 2),
        (0, 2, 3),
        (1, 0, 0),
    ]
