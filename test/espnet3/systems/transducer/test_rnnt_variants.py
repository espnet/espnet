"""Pruned losses and helpers shared with the kernel tests.

The behaviour of the pruned losses is checked twice: with the PyTorch reference
parts, which runs on CPU, and with the kernels of the library.
"""

import pytest
import torch

from espnet2.asr_transducer.joint_network import JointNetwork
from espnet3.systems.transducer.src.losses.base import LossInput
from espnet3.systems.transducer.src.losses.k2_pruning import choose_band_starts
from espnet3.systems.transducer.src.losses.pruned import (
    PrunedRNNTLoss,
    PrunedTDTLoss,
)
from test.espnet3.systems.transducer._device import DEVICE, needs_kernels
from test.espnet3.systems.transducer._reference import (
    ReferencePrunedRNNTLoss,
    ReferencePrunedTDTLoss,
    ReferenceRNNTLoss,
    ReferenceTDTLoss,
    compute_rnnt_loss,
)

VOCAB = 5


@pytest.fixture(params=["reference", pytest.param("kernels", marks=needs_kernels)])
def impl(request):
    """The device and the classes of one implementation of the losses."""
    if request.param == "reference":
        return torch.device("cpu"), ReferencePrunedRNNTLoss, ReferencePrunedTDTLoss
    return DEVICE, PrunedRNNTLoss, PrunedTDTLoss


def _inputs(frames=(7, 4), labels=(5, 2), seed=0, device="cpu", outputs=VOCAB):
    """Random encoder and decoder outputs behind a real joint network."""
    torch.manual_seed(seed)
    batch, T, U = len(frames), max(frames), max(labels)
    encoder_out = torch.randn(batch, T, 6)
    decoder_out = torch.randn(batch, U + 1, 3)
    targets = torch.randint(1, VOCAB, (batch, U))
    for b, length in enumerate(labels):
        targets[b, length:] = 0
    if outputs != VOCAB:
        torch.manual_seed(seed + 1)
    joint_network = JointNetwork(outputs, 6, 3, joint_space_size=8).to(device)
    encoder_out = encoder_out.to(device).requires_grad_()
    decoder_out = decoder_out.to(device).requires_grad_()
    return LossInput(
        encoder_out,
        torch.tensor(frames, device=device),
        targets.to(device),
        torch.tensor(labels, device=device),
        VOCAB,
        lambda: decoder_out,
        joint_network,
    )


def _pruned(cls, device="cpu", **kwargs):
    torch.manual_seed(7)
    loss = cls(**kwargs)
    loss.build(6, 3, VOCAB)
    return loss.to(device)


def _simple_loss(loss, inputs):
    logits = loss.encoder_projection(inputs.encoder_out).unsqueeze(2)
    logits = logits + loss.decoder_projection(inputs.compute_decoder_out()).unsqueeze(1)
    return compute_rnnt_loss(
        logits, inputs.targets, inputs.encoder_out_lens, inputs.target_lens
    ).mean()


def test_pruned_with_a_full_band_is_the_exact_loss(impl):
    device, pruned_class, _ = impl
    inputs = _inputs(device=device)
    loss = _pruned(pruned_class, device, prune_range=100, simple_loss_scale=0.5)
    expected = ReferenceRNNTLoss()(inputs) + 0.5 * _simple_loss(loss, inputs)
    torch.testing.assert_close(loss(inputs).float(), expected.float())


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("prune_range", [2, 3, 4])
def test_pruned_band_is_a_lower_bound(impl, prune_range, seed):
    device, pruned_class, _ = impl
    inputs = _inputs(frames=(8, 5, 2), labels=(6, 0, 5), seed=seed, device=device)
    loss = _pruned(pruned_class, device, prune_range=prune_range, simple_loss_scale=0.0)
    value = loss(inputs)
    # Dropping paths can only raise the negative log-likelihood, and a path
    # must survive: an unreachable end would give about 1e30.
    assert ReferenceRNNTLoss()(inputs).item() - 1e-4 <= value.item() < 1e3
    value.backward()
    assert all(
        torch.isfinite(p.grad).all()
        for p in inputs.joint_network.parameters()
        if p.grad is not None
    )


def test_band_starts_stay_connected():
    torch.manual_seed(0)
    frames, labels = torch.tensor([9, 6, 4]), torch.tensor([11, 0, 6])
    starts = choose_band_starts(
        torch.rand(3, 9, 12), torch.rand(3, 9, 11), frames, labels, 4
    )
    for b in range(3):
        band = starts[b, : frames[b]].tolist()
        assert band[0] == 0
        assert all(0 <= y - x < 4 for x, y in zip(band, band[1:]))
        assert 0 <= labels[b] - band[-1] < 4


def test_pruned_warmup_counts_training_steps_only(impl):
    device, pruned_class, _ = impl
    inputs = _inputs(device=device)
    loss = _pruned(pruned_class, device, warmup_steps=10)
    loss.train()(inputs)
    loss.eval()(inputs)
    assert loss.steps.item() == 1


def test_pruned_rejects_bad_arguments():
    with pytest.raises(ValueError):
        PrunedRNNTLoss(prune_range=1)
    with pytest.raises(ValueError, match="smoothing"):
        PrunedRNNTLoss(am_only_scale=0.6, lm_only_scale=0.6)


@pytest.mark.parametrize("am_only, lm_only", [(0.0, 0.25), (0.1, 0.1)])
def test_pruned_smoothing_changes_only_the_simple_loss(impl, am_only, lm_only):
    device, pruned_class, _ = impl
    inputs = _inputs(device=device)
    kwargs = dict(prune_range=100, simple_loss_scale=1.0, warmup_steps=0)
    plain = _pruned(pruned_class, device, **kwargs)(inputs)
    loss = _pruned(
        pruned_class,
        device,
        am_only_scale=am_only,
        lm_only_scale=lm_only,
        **kwargs,
    )
    smoothed = loss(inputs)
    assert torch.isfinite(smoothed) and not torch.isclose(plain, smoothed)
    smoothed.backward()
    assert torch.isfinite(loss.decoder_projection.weight.grad).all()
    # The band covers the lattice, so the pruned part is the exact loss.
    simple = smoothed - ReferenceRNNTLoss()(inputs)
    assert 0 < simple.item() < 1e3


def _value_and_gradients(loss, device="cpu"):
    """Loss and gradients with respect to the encoder, decoder and joint."""
    inputs = _inputs(frames=(7, 4, 6), labels=(5, 2, 0), device=device)
    value = loss(inputs)
    wanted = [inputs.encoder_out, inputs.compute_decoder_out()]
    wanted += list(inputs.joint_network.parameters())
    return value, torch.autograd.grad(value, wanted)


TDT_DURATIONS = [0, 1, 2, 3]


def _tdt_inputs(frames=(7, 4, 6), labels=(5, 2, 0), seed=0, device="cpu"):
    """Like ``_inputs``, with a joint network that also predicts durations."""
    return _inputs(frames, labels, seed, device, outputs=VOCAB + len(TDT_DURATIONS))


def _pruned_tdt(cls, device="cpu", **kwargs):
    return _pruned(cls, device, durations=TDT_DURATIONS, sigma=0.3, **kwargs)


@pytest.mark.parametrize("training", [False, True])
def test_pruned_tdt_with_a_band_over_the_whole_lattice(impl, training):
    """Then the pruned part is the TDT loss itself."""
    device, _, pruned_class = impl
    inputs = _tdt_inputs(device=device)
    loss = _pruned_tdt(pruned_class, device, prune_range=100, max_joint_rows=11)
    loss.train(training)
    tdt = ReferenceTDTLoss(durations=TDT_DURATIONS, sigma=0.3).train(training)
    expected = 0.5 * _simple_loss(loss, inputs) + tdt(inputs)
    torch.testing.assert_close(loss(inputs).float(), expected.float())


@pytest.mark.parametrize("prune_range", [2, 3])
def test_pruned_tdt_band_drops_paths_but_keeps_one(impl, prune_range):
    device, _, pruned_class = impl
    inputs = _tdt_inputs(device=device)
    whole = _pruned_tdt(pruned_class, device, prune_range=100).eval()(inputs)
    banded = _pruned_tdt(pruned_class, device, prune_range=prune_range).eval()(inputs)
    assert whole < banded < 1e6
    gradients = torch.autograd.grad(
        banded, [inputs.encoder_out, inputs.compute_decoder_out()]
    )
    assert all(g.isfinite().all() for g in gradients)


def test_pruned_tdt_omega_uses_the_rnnt_band(impl):
    device, rnnt_class, pruned_class = impl
    inputs = _tdt_inputs(device=device)
    rnnt = _pruned(rnnt_class, device, prune_range=3)
    loss = _pruned_tdt(pruned_class, device, prune_range=3, omega=1.0)
    torch.testing.assert_close(loss.train()(inputs), rnnt.train()(inputs))


@pytest.mark.parametrize(
    "kwargs", [dict(durations=[1, 2]), dict(durations=[0, 1, 1]), dict(omega=2.0)]
)
def test_pruned_tdt_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        PrunedTDTLoss(**kwargs)
