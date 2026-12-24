"""RNN-T loss variants."""

import math

import pytest
import torch

from espnet2.asr_transducer.joint_network import JointNetwork
from espnet3.systems.transducer.src.losses.backends import (
    TorchaudioRNNTLoss,
    WarpRNNTLoss,
)
from espnet3.systems.transducer.src.losses.base import LossInput
from espnet3.systems.transducer.src.losses.memory import (
    FlashRNNTLoss,
    FusedBatchRNNTLoss,
)
from espnet3.systems.transducer.src.losses.monotonic import MonotonicRNNTLoss
from espnet3.systems.transducer.src.losses.pruned import (
    PrunedRNNTLoss,
    PrunedTDTLoss,
    prune_ranges,
)
from espnet3.systems.transducer.src.losses.rnnt import RNNTLoss
from espnet3.systems.transducer.src.losses.tdt import TDTLoss

VOCAB = 5


def _inputs(frames=(7, 4), labels=(5, 2), seed=0):
    """Random encoder and decoder outputs behind a real joint network."""
    torch.manual_seed(seed)
    batch, T, U = len(frames), max(frames), max(labels)
    encoder_out = torch.randn(batch, T, 6)
    decoder_out = torch.randn(batch, U + 1, 3)
    targets = torch.randint(1, VOCAB, (batch, U))
    for b, length in enumerate(labels):
        targets[b, length:] = 0
    joint_network = JointNetwork(VOCAB, 6, 3, joint_space_size=8)
    return LossInput(
        encoder_out,
        torch.tensor(frames),
        targets,
        torch.tensor(labels),
        lambda: joint_network(encoder_out.unsqueeze(2), decoder_out.unsqueeze(1)),
        VOCAB,
        lambda: decoder_out,
        joint_network,
    )


def _pruned(**kwargs):
    loss = PrunedRNNTLoss(**kwargs)
    loss.build(6, 3, VOCAB)
    return loss


def _simple_loss(loss, inputs):
    logits = loss.encoder_projection(inputs.encoder_out).unsqueeze(2)
    logits = logits + loss.decoder_projection(inputs.decoder_out()).unsqueeze(1)
    simple = LossInput(**{**vars(inputs), "joint": lambda: logits})
    return RNNTLoss()(simple)


def test_torchaudio_backend_matches_lattice():
    pytest.importorskip("torchaudio")
    inputs = _inputs()
    torch.testing.assert_close(TorchaudioRNNTLoss()(inputs), RNNTLoss()(inputs).float())


def test_warp_backend():
    try:
        import warprnnt_pytorch  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="install_warp-transducer"):
            WarpRNNTLoss()
        return
    inputs = _inputs()
    torch.testing.assert_close(
        WarpRNNTLoss()(inputs), RNNTLoss()(inputs).float(), rtol=1e-4, atol=1e-4
    )


def test_monotonic_matches_enumeration():
    inputs = _inputs(frames=(5, 3), labels=(3, 1))
    log_probs = inputs.joint().log_softmax(-1).detach()

    def paths(b, t, u, T, U):
        if t == T:
            return [0.0] if u == U else []
        found = [float(log_probs[b, t, u, 0]) + r for r in paths(b, t + 1, u, T, U)]
        if u < U:
            emit = float(log_probs[b, t, u, inputs.targets[b, u]])
            found += [emit + r for r in paths(b, t + 1, u + 1, T, U)]
        return found

    expected = [
        -torch.tensor(paths(b, 0, 0, T, U), dtype=torch.float64).logsumexp(0).item()
        for b, (T, U) in enumerate([(5, 3), (3, 1)])
    ]
    actual = MonotonicRNNTLoss()(inputs).item()
    assert math.isclose(actual, sum(expected) / 2, rel_tol=1e-5)


def test_monotonic_ignores_impossible_utterance():
    loss = MonotonicRNNTLoss()(_inputs(frames=(2,), labels=(3,)))
    assert loss.item() == 0


def test_pruned_with_a_full_band_is_the_exact_loss():
    inputs = _inputs()
    loss = _pruned(prune_range=100, simple_loss_scale=0.5)
    expected = RNNTLoss()(inputs) + 0.5 * _simple_loss(loss, inputs)
    torch.testing.assert_close(loss(inputs), expected)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("prune_range", [2, 3, 4])
def test_pruned_band_is_a_lower_bound(prune_range, seed):
    inputs = _inputs(frames=(8, 5, 2), labels=(6, 0, 5), seed=seed)
    loss = _pruned(prune_range=prune_range, simple_loss_scale=0.0)
    value = loss(inputs)
    # Dropping paths can only raise the negative log-likelihood, and a path
    # must survive: an unreachable end would give about 1e30.
    assert RNNTLoss()(inputs).item() - 1e-4 <= value.item() < 1e3
    value.backward()
    assert all(
        torch.isfinite(p.grad).all()
        for p in inputs.joint_network.parameters()
        if p.grad is not None
    )


def test_prune_ranges_stay_connected():
    occupancy = torch.rand(3, 9, 12)
    frames, labels = torch.tensor([9, 6, 4]), torch.tensor([11, 0, 6])
    starts = prune_ranges(occupancy, frames, labels, 4)
    for b in range(3):
        band = starts[b, : frames[b]].tolist()
        assert band[0] == 0
        assert all(0 <= y - x < 4 for x, y in zip(band, band[1:]))
        assert 0 <= labels[b] - band[-1] < 4


def test_pruned_warmup_counts_training_steps_only():
    inputs = _inputs()
    loss = _pruned(warmup_steps=10)
    loss.train()(inputs)
    loss.eval()(inputs)
    assert loss.steps.item() == 1
    with pytest.raises(ValueError):
        PrunedRNNTLoss(prune_range=1)


def _value_and_gradients(loss, device="cpu"):
    """Loss and gradients with respect to the encoder, decoder and joint."""
    inputs = _inputs(frames=(7, 4, 6), labels=(5, 2, 0))
    encoder_out = inputs.encoder_out.to(device).requires_grad_()
    decoder_out = inputs.decoder_out().to(device).requires_grad_()
    inputs.joint_network.to(device)
    inputs.encoder_out = encoder_out
    inputs.encoder_out_lens = inputs.encoder_out_lens.to(device)
    inputs.targets = inputs.targets.to(device)
    inputs.target_lens = inputs.target_lens.to(device)
    inputs.decoder_out = lambda: decoder_out
    inputs.joint = lambda: inputs.joint_network(
        encoder_out.unsqueeze(2), decoder_out.unsqueeze(1)
    )
    value = loss(inputs)
    wanted = [encoder_out, decoder_out, *inputs.joint_network.parameters()]
    return value, torch.autograd.grad(value, wanted)


@pytest.mark.parametrize(
    "loss",
    [
        FlashRNNTLoss(max_joint_rows=1),
        FlashRNNTLoss(max_joint_rows=17),
        FlashRNNTLoss(),
        FusedBatchRNNTLoss(fused_batch_size=1),
        FusedBatchRNNTLoss(fused_batch_size=2),
        FusedBatchRNNTLoss(fused_batch_size=8),
    ],
)
def test_memory_saving_losses_are_exact(loss):
    value, gradients = _value_and_gradients(loss)
    expected, expected_gradients = _value_and_gradients(RNNTLoss())
    torch.testing.assert_close(value.float(), expected.float())
    for got, want in zip(gradients, expected_gradients):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("loss", [FlashRNNTLoss, FusedBatchRNNTLoss])
def test_memory_saving_losses_reject_bad_sizes(loss):
    with pytest.raises(ValueError):
        loss(0)


TDT_DURATIONS = [0, 1, 2, 3]


def _tdt_inputs(frames=(7, 4, 6), labels=(5, 2, 0), seed=0, device="cpu"):
    """Like ``_inputs``, with a joint network that also predicts durations."""
    inputs = _inputs(frames, labels, seed)
    torch.manual_seed(seed + 1)
    joint_network = JointNetwork(VOCAB + len(TDT_DURATIONS), 6, 3, joint_space_size=8)
    joint_network.to(device)
    encoder_out = inputs.encoder_out.to(device).requires_grad_()
    decoder_out = inputs.decoder_out().to(device).requires_grad_()
    return LossInput(
        encoder_out,
        inputs.encoder_out_lens.to(device),
        inputs.targets.to(device),
        inputs.target_lens.to(device),
        lambda: joint_network(encoder_out.unsqueeze(2), decoder_out.unsqueeze(1)),
        VOCAB,
        lambda: decoder_out,
        joint_network,
    )


def _pruned_tdt(device="cpu", **kwargs):
    torch.manual_seed(7)
    loss = PrunedTDTLoss(durations=TDT_DURATIONS, sigma=0.3, **kwargs)
    loss.build(6, 3, VOCAB)
    return loss.to(device)


@pytest.mark.parametrize("training", [False, True])
def test_pruned_tdt_with_a_band_over_the_whole_lattice(training):
    """Then the pruned part is the TDT loss itself."""
    inputs = _tdt_inputs()
    loss = _pruned_tdt(prune_range=100, max_joint_rows=11).train(training)
    tdt = TDTLoss(durations=TDT_DURATIONS, sigma=0.3).train(training)
    expected = 0.5 * _simple_loss(loss, inputs) + tdt(inputs)
    torch.testing.assert_close(loss(inputs), expected)


@pytest.mark.parametrize("prune_range", [2, 3])
def test_pruned_tdt_band_drops_paths_but_keeps_one(prune_range):
    inputs = _tdt_inputs()
    whole = _pruned_tdt(prune_range=100).eval()(inputs)
    banded = _pruned_tdt(prune_range=prune_range).eval()(inputs)
    assert whole < banded < 1e6
    gradients = torch.autograd.grad(banded, [inputs.encoder_out, inputs.decoder_out()])
    assert all(g.isfinite().all() for g in gradients)


def test_pruned_tdt_omega_uses_the_rnnt_band():
    inputs = _tdt_inputs()
    torch.manual_seed(7)
    rnnt = PrunedRNNTLoss(prune_range=3)
    rnnt.build(6, 3, VOCAB)
    loss = _pruned_tdt(prune_range=3, omega=1.0)
    torch.testing.assert_close(loss.train()(inputs), rnnt.train()(inputs))


@pytest.mark.parametrize(
    "kwargs", [dict(durations=[1, 2]), dict(durations=[0, 1, 1]), dict(omega=2.0)]
)
def test_pruned_tdt_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        PrunedTDTLoss(**kwargs)
