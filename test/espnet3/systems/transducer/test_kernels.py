"""Triton kernels against the PyTorch implementations.

Run on a GPU, or on CPU with ``TRITON_INTERPRET=1`` (slow).
"""

import numpy as np
import pytest
import torch

from espnet3.systems.transducer.src.kernels import LOG_ZERO, are_kernels_available
from espnet3.systems.transducer.src.losses.pruned import (
    PrunedRNNTLoss,
    PrunedTDTLoss,
)
from espnet3.systems.transducer.src.losses.rnnt import RNNTLoss
from espnet3.systems.transducer.src.losses.tdt import TDTLoss
from test.espnet3.systems.transducer._device import DEVICE, needs_kernels
from test.espnet3.systems.transducer._exact import enumerate_tdt_paths
from test.espnet3.systems.transducer._exact import exact as _exact
from test.espnet3.systems.transducer._reference import (
    ReferencePrunedRNNTLoss,
    ReferencePrunedTDTLoss,
    ReferenceRNNTLoss,
    ReferenceTDTLoss,
    compute_lattice_log_likelihood,
)
from test.espnet3.systems.transducer.test_rnnt_variants import (
    VOCAB,
    _inputs,
    _pruned_tdt,
    _value_and_gradients,
)
from test.espnet3.systems.transducer.test_rnnt_variants import (
    _tdt_inputs as _tdt_loss_inputs,
)


def test_kernels_are_refused_where_they_cannot_run(monkeypatch):
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    assert not are_kernels_available(torch.device("cpu"))


@needs_kernels
@pytest.mark.parametrize("positions", [1, 2, 7, 33])
def test_lattice_kernel(positions):
    from espnet3.systems.transducer.src.kernels.lattice import (
        compute_rnnt_log_likelihood,
    )

    torch.manual_seed(positions)
    U = positions - 1
    frames = torch.tensor([9, 4, 1], device=DEVICE)
    labels = torch.tensor([U, U // 2, 0], device=DEVICE)
    blank = (-torch.rand(3, 9, positions, device=DEVICE) * 3).requires_grad_()
    label = (-torch.rand(3, 9, U, device=DEVICE) * 3).requires_grad_()

    actual = compute_rnnt_log_likelihood(blank, label, frames, labels)
    expected = compute_lattice_log_likelihood(
        torch.stack([torch.full_like(blank, LOG_ZERO), blank], -1),
        torch.stack([label, torch.full_like(label, LOG_ZERO)], -1),
        (0, 1),
        frames,
        labels,
    )
    torch.testing.assert_close(actual, expected)
    got = torch.autograd.grad(actual.sum(), (blank, label))
    want = torch.autograd.grad(expected.sum(), (blank, label))
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)


@needs_kernels
@pytest.mark.parametrize("vocab", [1, 2, 5, 1023, 1024, 1025, 2048, 2049, 2500, 50000])
def test_logit_kernel(vocab):
    from espnet3.systems.transducer.src.kernels.logits import (
        compute_blank_and_target_log_probs,
    )

    torch.manual_seed(vocab)
    logits = (torch.randn(6, vocab, device=DEVICE) * 5).requires_grad_()
    targets = torch.randint(0, vocab, (6,), device=DEVICE)
    targets[0], targets[1] = 0, vocab - 1  # both ends of the vocabulary
    weights = torch.randn(2, 6, device=DEVICE)
    blank, label = compute_blank_and_target_log_probs(logits, targets)
    log_probs = logits.log_softmax(-1)
    want_blank = log_probs[:, 0]
    want_label = log_probs.gather(1, targets[:, None])[:, 0]
    torch.testing.assert_close(blank, want_blank)
    torch.testing.assert_close(label, want_label)
    got = torch.autograd.grad((weights * torch.stack([blank, label])).sum(), logits)
    want = torch.autograd.grad(
        (weights * torch.stack([want_blank, want_label])).sum(), logits
    )
    torch.testing.assert_close(got[0], want[0])


@needs_kernels
@pytest.mark.parametrize("rows", [1, 17, 200000])
def test_rnnt_loss_with_kernels(rows):
    value, gradients = _value_and_gradients(RNNTLoss(rows), DEVICE)
    expected, expected_gradients = _value_and_gradients(ReferenceRNNTLoss(), DEVICE)
    torch.testing.assert_close(value.float(), expected.float())
    for got, want in zip(gradients, expected_gradients):
        torch.testing.assert_close(got, want)


@needs_kernels
@pytest.mark.skipif(DEVICE.type != "cuda", reason="bfloat16 autocast on GPU")
def test_rnnt_loss_with_kernels_under_bfloat16():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        value, gradients = _value_and_gradients(RNNTLoss(17), DEVICE)
    expected, expected_gradients = _value_and_gradients(ReferenceRNNTLoss(), DEVICE)
    torch.testing.assert_close(value.float(), expected.float(), rtol=1e-2, atol=1e-2)
    for got, want in zip(gradients, expected_gradients):
        torch.testing.assert_close(got, want, rtol=5e-2, atol=5e-2)


def _pruned_value_and_gradients(cls, prune_range, seed, **kwargs):
    inputs = _inputs(frames=(8, 5, 2), labels=(6, 0, 5), seed=seed, device=DEVICE)
    torch.manual_seed(100 + seed)
    loss = cls(prune_range=prune_range, **kwargs)
    loss.build(6, 3, VOCAB)
    loss.to(DEVICE)
    value = loss(inputs)
    wanted = [inputs.encoder_out, inputs.decoder_out]
    wanted += [*inputs.joint_network.parameters(), *loss.parameters()]
    return value, torch.autograd.grad(value, wanted)


@needs_kernels
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("prune_range", [2, 4, 100])
def test_pruned_loss_with_kernels(prune_range, seed):
    """The kernel path must be the same loss as the banded PyTorch recursion."""
    value, gradients = _pruned_value_and_gradients(
        PrunedRNNTLoss, prune_range, seed, max_joint_rows=7
    )
    expected, expected_gradients = _pruned_value_and_gradients(
        ReferencePrunedRNNTLoss, prune_range, seed
    )
    torch.testing.assert_close(value.float(), expected.float())
    for got, want in zip(gradients, expected_gradients):
        torch.testing.assert_close(got, want)


@needs_kernels
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("impossible_blank", [False, True])
def test_lattice_gradients_match_autograd(dtype, impossible_blank):
    from espnet3.systems.transducer.src.kernels.lattice import (
        compute_rnnt_log_likelihood,
    )

    blank = -torch.arange(1, 16, device=DEVICE).reshape(1, 5, 3) / 8
    label = -torch.arange(1, 11, device=DEVICE).reshape(1, 5, 2) / 8
    if impossible_blank:
        blank[0, 1, 1] = float("-inf")
    frames = torch.tensor([5], device=DEVICE)
    labels = torch.tensor([2], device=DEVICE)

    def reference(blank, label):
        return compute_lattice_log_likelihood(
            torch.stack([torch.full_like(blank, LOG_ZERO), blank], dim=-1),
            torch.stack([label, torch.full_like(label, LOG_ZERO)], dim=-1),
            (0, 1),
            frames,
            labels,
        )

    results = []
    for fn, kind in [
        (lambda b, l: compute_rnnt_log_likelihood(b, l, frames, labels), dtype),
        (reference, torch.float64),
    ]:
        inputs = [x.to(kind).requires_grad_() for x in (blank, label)]
        value = fn(*inputs)
        results.append([value, *torch.autograd.grad(value.sum(), inputs)])
    for got, want in zip(*results):
        torch.testing.assert_close(got.float(), want.float(), atol=1e-2, rtol=1e-2)


@needs_kernels
@pytest.mark.parametrize("masked", [slice(0, 1), slice(0, 1024), slice(1024, 2048)])
def test_normalization_with_minus_infinity(masked):
    from espnet3.systems.transducer.src.kernels.logits import (
        compute_blank_and_target_log_probs,
    )

    logits = torch.randn(3, 3000, device=DEVICE)
    logits[:, masked] = float("-inf")
    targets = torch.tensor([2999, 2500, 2100], device=DEVICE)
    blank, label = compute_blank_and_target_log_probs(logits, targets)
    want = logits.log_softmax(-1)
    torch.testing.assert_close(blank, want[:, 0])
    torch.testing.assert_close(label, want.gather(1, targets[:, None])[:, 0])


@needs_kernels
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_rnnt_loss_on_the_second_gpu():
    device = torch.device("cuda:1")
    value, _ = _value_and_gradients(RNNTLoss(17), device)
    expected, _ = _value_and_gradients(ReferenceRNNTLoss(), device)
    torch.testing.assert_close(value.float(), expected.float())


@needs_kernels
@pytest.mark.parametrize("target", [-1, 8])
def test_target_outside_the_vocabulary_is_rejected(target):
    from espnet3.systems.transducer.src.kernels.logits import (
        compute_blank_and_target_log_probs,
    )

    logits = torch.randn(2, 8, device=DEVICE)
    with pytest.raises(ValueError, match="Targets"):
        compute_blank_and_target_log_probs(
            logits, torch.tensor([3, target], device=DEVICE)
        )


@needs_kernels
@pytest.mark.parametrize("frames, labels", [(5, 2), (4, 3)])
def test_length_beyond_the_lattice_is_rejected(frames, labels):
    from espnet3.systems.transducer.src.kernels.lattice import (
        compute_rnnt_log_likelihood,
    )

    with pytest.raises(ValueError, match="_lengths"):
        compute_rnnt_log_likelihood(
            torch.zeros(1, 4, 3, device=DEVICE),
            torch.zeros(1, 4, 2, device=DEVICE),
            torch.tensor([frames], device=DEVICE),
            torch.tensor([labels], device=DEVICE),
        )


def _lattice_inputs(seed=0, frames=(6, 4, 5), labels=(4, 4, 2)):
    generator = torch.Generator().manual_seed(seed)
    shape = (len(frames), max(frames), max(labels) + 1)
    blank = -torch.rand(shape, generator=generator) * 3
    label = -torch.rand(shape, generator=generator)[:, :, :-1] * 3
    return blank, label, torch.tensor(frames), torch.tensor(labels)


def _kernel_value_and_gradients(blank, label, frames, labels):
    from espnet3.systems.transducer.src.kernels.lattice import (
        compute_rnnt_log_likelihood,
    )

    blank = blank.clone().to(DEVICE).requires_grad_()
    label = label.clone().to(DEVICE).requires_grad_()
    value = compute_rnnt_log_likelihood(
        blank, label, frames.to(DEVICE), labels.to(DEVICE)
    )
    gradients = torch.autograd.grad(value.sum(), (blank, label))
    return value.detach().cpu(), gradients[0].cpu(), gradients[1].cpu()


def _impossible_label(blank, label, value):
    label[0, 2, 1] = value


def _impossible_label_in_every_frame(blank, label, value):
    label[0, :, 1] = value


def _impossible_blank(blank, label, value):
    blank[0, 1, 1] = value


def _impossible_final_blank(blank, label, value):
    blank[0, 5, 4] = value


def _impossible_first_arcs(blank, label, value):
    blank[0, 0, 0] = value
    label[0, 0, 0] = value


@needs_kernels
@pytest.mark.parametrize("value", [float("-inf"), -1e30, -1e35])
@pytest.mark.parametrize(
    "edit",
    [
        _impossible_label,
        _impossible_label_in_every_frame,
        _impossible_blank,
        _impossible_final_blank,
        _impossible_first_arcs,
    ],
)
def test_lattice_with_impossible_transitions(edit, value):
    """Impossible arcs must not disturb the other paths or the gradients."""
    blank, label, frames, labels = _lattice_inputs()
    edit(blank, label, value)
    got, blank_grad, label_grad = _kernel_value_and_gradients(
        blank, label, frames, labels
    )
    for b in range(len(frames)):
        exact_blank, exact_label = blank[b].clone(), label[b].clone()
        exact_blank[exact_blank <= -1e30] = float("-inf")
        exact_label[exact_label <= -1e30] = float("-inf")
        want, want_blank, want_label = _exact(
            exact_blank, exact_label, int(frames[b]), int(labels[b])
        )
        if want == float("-inf"):
            assert got[b] < -1e29
        else:
            assert got[b].item() == pytest.approx(want, abs=1e-6)
        np.testing.assert_allclose(blank_grad[b].numpy(), want_blank, atol=1e-6)
        np.testing.assert_allclose(label_grad[b].numpy(), want_label, atol=1e-6)


@needs_kernels
@pytest.mark.parametrize("seed", range(4))
def test_lattice_matches_plain_loops(seed):
    blank, label, frames, labels = _lattice_inputs(
        seed, frames=(9, 1, 7, 3), labels=(6, 6, 0, 5)
    )
    # Some arcs impossible at random, some log-probabilities far apart.
    generator = torch.Generator().manual_seed(100 + seed)
    blank[torch.rand(blank.shape, generator=generator) < 0.1] = float("-inf")
    label[torch.rand(label.shape, generator=generator) < 0.1] = float("-inf")
    label[torch.rand(label.shape, generator=generator) < 0.1] *= 300
    got, blank_grad, label_grad = _kernel_value_and_gradients(
        blank, label, frames, labels
    )
    for b in range(len(frames)):
        want, want_blank, want_label = _exact(
            blank[b], label[b], int(frames[b]), int(labels[b])
        )
        if want == float("-inf"):
            assert got[b] < -1e29
        else:
            assert got[b].item() == pytest.approx(want, abs=1e-6)
        np.testing.assert_allclose(blank_grad[b].numpy(), want_blank, atol=1e-6)
        np.testing.assert_allclose(label_grad[b].numpy(), want_label, atol=1e-6)


@needs_kernels
@pytest.mark.parametrize("in_blank", [True, False])
def test_lattice_reports_nan_of_the_utterance_that_has_it(in_blank):
    blank, label, frames, labels = _lattice_inputs()
    (blank if in_blank else label)[0, 2, 1] = float("nan")
    value, blank_grad, label_grad = _kernel_value_and_gradients(
        blank, label, frames, labels
    )
    assert value[0].isnan() and value[1:].isfinite().all()
    assert blank_grad[0, : frames[0], : labels[0] + 1].isnan().all()
    assert label_grad[0, : frames[0], : labels[0]].isnan().all()
    assert blank_grad[1:].isfinite().all() and label_grad[1:].isfinite().all()


@needs_kernels
def test_lattice_ignores_nan_in_padding():
    blank, label, frames, labels = _lattice_inputs()
    clean = _kernel_value_and_gradients(blank, label, frames, labels)
    blank[1, 4:] = float("nan")  # frames after the end of utterance 1
    label[1, 4:] = float("nan")
    blank[2, :, 3:] = float("nan")  # positions after its last label
    label[2, :, 2:] = float("nan")
    padded = _kernel_value_and_gradients(blank, label, frames, labels)
    for got, want in zip(padded, clean):
        torch.testing.assert_close(got, want)


@needs_kernels
def test_lattice_utterance_without_frames():
    blank, label, frames, labels = _lattice_inputs(frames=(6, 0, 0), labels=(4, 4, 0))
    value, blank_grad, label_grad = _kernel_value_and_gradients(
        blank, label, frames, labels
    )
    assert value[1] < -1e29 and value[2] == 0
    assert blank_grad[1:].eq(0).all() and label_grad[1:].eq(0).all()
    assert blank_grad[0].isfinite().all() and label_grad[0].isfinite().all()


@needs_kernels
@pytest.mark.parametrize(
    "batch, frames, positions, vocab",
    [(1, 1, 1, 1), (2, 3, 4, 5), (3, 2, 5, 1023), (2, 4, 3, 1025), (1, 5, 2, 3000)],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_simple_normalizer_kernel(batch, frames, positions, vocab, dtype):
    from espnet3.systems.transducer.src.kernels.simple import (
        compute_simple_log_normalizer,
    )

    generator = torch.Generator().manual_seed(vocab)
    am = torch.randn(batch, frames, vocab, generator=generator) * 3
    lm = torch.randn(batch, positions, vocab, generator=generator) * 3
    weights = torch.randn(batch, frames, positions, generator=generator).to(DEVICE)
    am, lm = am.to(DEVICE, dtype), lm.to(DEVICE, dtype)

    def run(function, kind):
        inputs = [x.to(kind).requires_grad_() for x in (am, lm)]
        value = function(*inputs)
        gradients = torch.autograd.grad((value * weights).sum(), inputs)
        return [value.detach().float(), *[g.float() for g in gradients]]

    got = run(compute_simple_log_normalizer, dtype)
    want = run(
        lambda am, lm: torch.logsumexp(am[:, :, None] + lm[:, None], -1), torch.double
    )
    tolerance = 1e-4 if dtype == torch.float32 else 1e-2
    for got_part, want_part in zip(got, want):
        torch.testing.assert_close(got_part, want_part, atol=tolerance, rtol=tolerance)

    # A known normalizer gives the same gradients without the forward kernel.
    known = got[0]
    again = run(lambda am, lm: compute_simple_log_normalizer(am, lm, known), dtype)
    for got_part, want_part in zip(again, got):
        torch.testing.assert_close(got_part, want_part)


@needs_kernels
def test_simple_normalizer_keeps_nan():
    from espnet3.systems.transducer.src.kernels.simple import (
        compute_simple_log_normalizer,
    )

    am = torch.randn(1, 2, 3000, device=DEVICE)
    lm = torch.randn(1, 2, 3000, device=DEVICE)
    am[0, 1, 2500] = float("nan")
    value = compute_simple_log_normalizer(am, lm)
    assert value[0, 0].isfinite().all() and value[0, 1].isnan().all()


@needs_kernels
def test_simple_normalizer_rejects_mismatched_shapes():
    from espnet3.systems.transducer.src.kernels.simple import (
        compute_simple_log_normalizer,
    )

    with pytest.raises(ValueError, match="Shapes"):
        compute_simple_log_normalizer(
            torch.zeros(2, 3, 7, device=DEVICE), torch.zeros(2, 4, 8, device=DEVICE)
        )


def _tdt_reference(blank, label, duration, durations, frames, labels):
    return compute_lattice_log_likelihood(
        blank[..., None] + duration,
        label[..., None] + duration[:, :, :-1],
        durations,
        frames,
        labels,
    )


def _tdt_inputs(seed, durations, frames=(9, 4, 1, 6), labels=(6, 3, 0, 6)):
    generator = torch.Generator().manual_seed(seed)
    shape = (len(frames), max(frames), max(labels) + 1)
    blank = -torch.rand(shape, generator=generator) * 3
    label = -torch.rand(shape, generator=generator)[:, :, :-1] * 3
    duration = torch.randn(*shape, len(durations), generator=generator)
    duration = duration.log_softmax(-1)
    lengths = torch.tensor(frames, device=DEVICE), torch.tensor(labels, device=DEVICE)
    return [x.to(DEVICE) for x in (blank, label, duration)], lengths, generator


def _tdt_both(tensors, durations, lengths):
    from espnet3.systems.transducer.src.kernels.tdt import compute_tdt_log_likelihood

    results = []
    for function, kind in [
        (compute_tdt_log_likelihood, torch.float32),
        (_tdt_reference, torch.float64),
    ]:
        inputs = [x.to(kind).requires_grad_() for x in tensors]
        value = function(*inputs, durations, *lengths)
        gradients = torch.autograd.grad(value.sum(), inputs)
        results.append([value.detach().double(), *[g.double() for g in gradients]])
    return results


TDT_DURATIONS = [[0, 1], [0, 1, 2, 3, 4], [1], [1, 2], [0, 1, 3], [2, 0, 1], [0, 2]]


@needs_kernels
@pytest.mark.parametrize("durations", TDT_DURATIONS)
@pytest.mark.parametrize("seed", range(3))
def test_tdt_kernel(durations, seed):
    """Value and gradients of the PyTorch lattice, which enumeration checks."""
    tensors, lengths, _ = _tdt_inputs(seed, durations)
    got, want = _tdt_both(tensors, durations, lengths)
    for b in range(len(got[0])):
        if want[0][b] < -1e29:  # no path, e.g. durations that cannot fill T
            assert got[0][b] < -1e29
            assert all(part[b].eq(0).all() for part in got[1:])
            continue
        for got_part, want_part in zip(got, want):
            torch.testing.assert_close(got_part[b], want_part[b], atol=1e-6, rtol=1e-6)


@needs_kernels
@pytest.mark.parametrize("value", [float("-inf"), -1e30])
@pytest.mark.parametrize("seed", range(3))
def test_tdt_kernel_with_impossible_transitions(seed, value):
    durations = [0, 1, 2]
    tensors, lengths, generator = _tdt_inputs(seed, durations)
    for tensor in tensors:
        hit = torch.rand(tensor.shape, generator=generator) < 0.1
        tensor[hit.to(DEVICE)] = value
    got, want = _tdt_both(tensors, durations, lengths)
    for b in range(len(got[0])):
        if want[0][b] < -1e29:
            assert got[0][b] < -1e29
            assert all(part[b].eq(0).all() for part in got[1:])
            continue
        for got_part, want_part in zip(got, want):
            torch.testing.assert_close(got_part[b], want_part[b], atol=1e-6, rtol=1e-6)


@needs_kernels
def test_tdt_kernel_reports_nan_of_the_utterance_that_has_it():
    from espnet3.systems.transducer.src.kernels.tdt import compute_tdt_log_likelihood

    durations = [0, 1, 2]
    (blank, label, duration), lengths, _ = _tdt_inputs(0, durations)
    duration[0, 2, 1, 1] = float("nan")
    blank[1, 5:] = float("nan")  # frames after the end of utterance 1
    duration[1, :, 4:] = float("nan")  # positions after its last label
    inputs = [x.requires_grad_() for x in (blank, label, duration)]
    value = compute_tdt_log_likelihood(*inputs, durations, *lengths)
    gradients = torch.autograd.grad(value.sum(), inputs)
    assert value[0].isnan() and value[1:].isfinite().all()
    assert gradients[0][0, :9, :7].isnan().all()
    assert all(g[1:].isfinite().all() for g in gradients)


@needs_kernels
def test_tdt_kernel_rejects_inputs_that_do_not_fit():
    from espnet3.systems.transducer.src.kernels.tdt import compute_tdt_log_likelihood

    (blank, label, duration), lengths, _ = _tdt_inputs(0, [0, 1])
    with pytest.raises(ValueError, match="Shapes"):
        compute_tdt_log_likelihood(blank, label, duration, [0, 1, 2], *lengths)
    with pytest.raises(ValueError, match="durations"):
        compute_tdt_log_likelihood(blank, label, duration, [1, 1], *lengths)
    with pytest.raises(ValueError, match="frame_lengths"):
        compute_tdt_log_likelihood(
            blank, label, duration, [0, 1], lengths[0] + 1, lengths[1]
        )


def _tdt_loss_value_and_gradients(cls, training, omega=0.0, device=DEVICE, **kwargs):
    durations = [0, 1, 2, 3]
    inputs = _inputs(
        frames=(7, 4, 6),
        labels=(5, 2, 0),
        device=device,
        outputs=VOCAB + len(durations),
    )
    loss = cls(durations=durations, sigma=0.3, omega=omega, **kwargs)
    value = loss.train(training)(inputs)
    wanted = [inputs.encoder_out, inputs.decoder_out]
    wanted += list(inputs.joint_network.parameters())
    return value, torch.autograd.grad(value, wanted)


@needs_kernels
@pytest.mark.parametrize("rows", [1, 17, 25000])
@pytest.mark.parametrize("training, omega", [(False, 0.0), (True, 0.0), (True, 1.0)])
def test_tdt_loss_with_kernels(training, omega, rows):
    """Tiles and kernels must give the loss of the whole joint network."""
    value, gradients = _tdt_loss_value_and_gradients(
        TDTLoss, training, omega, max_joint_rows=rows
    )
    expected, expected_gradients = _tdt_loss_value_and_gradients(
        ReferenceTDTLoss, training, omega
    )
    torch.testing.assert_close(value.float(), expected.float())
    for got, want in zip(gradients, expected_gradients):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


@needs_kernels
def test_tdt_under_normalization_only_in_training():
    training, _ = _tdt_loss_value_and_gradients(TDTLoss, True)
    evaluation, _ = _tdt_loss_value_and_gradients(TDTLoss, False)
    assert training > evaluation


@pytest.mark.parametrize(
    "loss",
    [RNNTLoss(), TDTLoss(), PrunedRNNTLoss(), PrunedTDTLoss()],
    ids=lambda loss: type(loss).__name__,
)
def test_losses_refuse_devices_without_kernels(loss, monkeypatch):
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    if isinstance(loss, PrunedRNNTLoss):
        loss.build(6, 3, VOCAB)
    inputs = _tdt_loss_inputs() if loss.extra_outputs else _inputs()  # CPU tensors
    with pytest.raises(RuntimeError, match="cannot run"):
        loss(inputs)


@needs_kernels
@pytest.mark.parametrize("prune_range", [2, 4, 100])
@pytest.mark.parametrize("training, omega", [(False, 0.0), (True, 0.0), (True, 1.0)])
def test_pruned_tdt_loss_with_kernels(training, omega, prune_range):
    """The kernels must give the loss of the PyTorch recursions."""
    results = []
    for cls in (PrunedTDTLoss, ReferencePrunedTDTLoss):
        inputs = _tdt_loss_inputs(frames=(8, 5, 2), labels=(6, 0, 5), device=DEVICE)
        loss = _pruned_tdt(
            cls,
            DEVICE,
            prune_range=prune_range,
            omega=omega,
            max_joint_rows=7,
        ).train(training)
        value = loss(inputs)
        wanted = [inputs.encoder_out, inputs.decoder_out]
        wanted += [*inputs.joint_network.parameters(), *loss.parameters()]
        results.append((value, torch.autograd.grad(value, wanted)))
    (value, gradients), (expected, expected_gradients) = results
    torch.testing.assert_close(value.float(), expected.float())
    for got, want in zip(gradients, expected_gradients):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


def _assert_lattice_matches_loops(frames, labels):
    blank, label, frames, labels = _lattice_inputs(0, frames, labels)
    got, blank_grad, label_grad = _kernel_value_and_gradients(
        blank, label, frames, labels
    )
    for b in range(len(frames)):
        want, want_blank, want_label = _exact(
            blank[b], label[b], int(frames[b]), int(labels[b])
        )
        assert got[b].item() == pytest.approx(want, rel=1e-6)
        np.testing.assert_allclose(blank_grad[b].numpy(), want_blank, atol=1e-5)
        np.testing.assert_allclose(label_grad[b].numpy(), want_label, atol=1e-5)


@needs_kernels
@pytest.mark.parametrize("positions", [15, 16, 17, 31, 32, 33, 64, 65, 128, 129])
def test_lattice_around_block_sizes(positions):
    """The label axis is scanned in blocks of a power of two."""
    _assert_lattice_matches_loops((20, 13), (positions - 1, positions // 2))


@needs_kernels
def test_lattice_of_a_long_utterance():
    """Errors of the recursions would accumulate over many frames."""
    _assert_lattice_matches_loops((1000, 731), (200, 57))


@needs_kernels
@pytest.mark.parametrize("durations", TDT_DURATIONS)
def test_tdt_kernel_matches_enumeration(durations):
    """Every path listed one by one, sharing no recursion with the kernel."""
    from espnet3.systems.transducer.src.kernels.tdt import compute_tdt_log_likelihood

    frames, labels = (5, 4, 3), (3, 1, 0)
    tensors, lengths, _ = _tdt_inputs(0, durations, frames, labels)
    inputs = [x.requires_grad_() for x in tensors]
    value = compute_tdt_log_likelihood(*inputs, durations, *lengths)
    gradients = torch.autograd.grad(value.sum(), inputs)
    for b in range(len(frames)):
        want, *want_gradients = enumerate_tdt_paths(
            *[x[b].detach() for x in inputs], durations, frames[b], labels[b]
        )
        if want == float("-inf"):
            assert value[b] < -1e29
        else:
            assert value[b].item() == pytest.approx(want, abs=1e-5)
        for got_part, want_part in zip(gradients, want_gradients):
            np.testing.assert_allclose(got_part[b].cpu().numpy(), want_part, atol=1e-5)


@needs_kernels
@pytest.mark.parametrize("durations", [[0, 1, 2, 3, 4], [1, 2]])
def test_tdt_kernel_of_a_long_utterance(durations):
    tensors, lengths, _ = _tdt_inputs(0, durations, (300, 221), (60, 17))
    got, want = _tdt_both(tensors, durations, lengths)
    for got_part, want_part in zip(got, want):
        torch.testing.assert_close(got_part, want_part, atol=1e-5, rtol=1e-6)


@needs_kernels
@pytest.mark.skipif(DEVICE.type != "cuda", reason="bfloat16 autocast on GPU")
@pytest.mark.parametrize("name", ["tdt", "pruned_rnnt", "pruned_tdt"])
def test_loss_with_kernels_under_bfloat16(name):
    """Training runs the losses under bfloat16 autocast."""

    def run(kernels):
        if name == "tdt":
            cls = TDTLoss if kernels else ReferenceTDTLoss
            return _tdt_loss_value_and_gradients(cls, training=False)
        if name == "pruned_rnnt":
            cls = PrunedRNNTLoss if kernels else ReferencePrunedRNNTLoss
            return _pruned_value_and_gradients(cls, prune_range=4, seed=0)
        cls = PrunedTDTLoss if kernels else ReferencePrunedTDTLoss
        inputs = _tdt_loss_inputs(frames=(8, 5, 2), labels=(6, 0, 5), device=DEVICE)
        loss = _pruned_tdt(cls, DEVICE, prune_range=4)
        value = loss.eval()(inputs)
        wanted = [inputs.encoder_out, inputs.decoder_out]
        wanted += [*inputs.joint_network.parameters(), *loss.parameters()]
        return value, torch.autograd.grad(value, wanted)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        value, gradients = run(True)
    expected, expected_gradients = run(False)
    torch.testing.assert_close(value.float(), expected.float(), rtol=1e-2, atol=1e-2)
    for got, want in zip(gradients, expected_gradients):
        torch.testing.assert_close(got, want, rtol=5e-2, atol=5e-2)
