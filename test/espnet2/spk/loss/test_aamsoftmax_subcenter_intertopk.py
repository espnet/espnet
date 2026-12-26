import pytest
import torch

import espnet2.spk.loss.aamsoftmax_subcenter_intertopk as sub
from espnet2.spk.loss.aamsoftmax_subcenter_intertopk import (
    ArcMarginProduct_intertopk_subcenter,
)

NOUT = 8
NCLASSES = 4
K = 2


def _make_loss():
    """Build a small sub-center inter-topk loss for testing."""
    return ArcMarginProduct_intertopk_subcenter(
        nout=NOUT, nclasses=NCLASSES, K=K, mp=0.06, k_top=2
    )


@pytest.mark.parametrize("autocast", [False, True], ids=["fp32", "bf16"])
def test_aligned_embedding_gives_finite_grads(autocast):
    """An embedding equal to a class sub-center (cos == 1) gives finite grads."""
    torch.manual_seed(0)
    loss_module = _make_loss()
    label = torch.arange(NCLASSES)
    # Weight rows are laid out as (class, sub-center); take sub-center 0.
    emb = loss_module.weight.detach()[label * K].clone().requires_grad_(True)

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        loss, _, _ = loss_module(emb, label)
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(emb.grad).all()
    assert torch.isfinite(loss_module.weight.grad).all()


def test_ordinary_inputs_unchanged():
    """The loss equals the one computed with the previous sqrt expression."""
    torch.manual_seed(0)
    loss_module = _make_loss()
    emb = torch.randn(6, NOUT)
    label = torch.randint(0, NCLASSES, (6,))

    def reference(cosine):
        """Return the sine as computed before sine_from_cosine was introduced."""
        return torch.sqrt(1.0 - torch.pow(cosine, 2))

    loss, _, _ = loss_module(emb, label)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sub, "sine_from_cosine", reference)
        ref_loss, _, _ = loss_module(emb, label)

    assert torch.equal(loss, ref_loss)


def _expected_loss(loss_module, emb, label, margin, penalty, k_top):
    """Compute the loss from cos(t + margin) for targets, cos(t - penalty) for topk."""
    weight = torch.nn.functional.normalize(loss_module.weight)
    cosine = torch.nn.functional.normalize(emb) @ weight.T
    theta = cosine.view(len(emb), NCLASSES, K).amax(2).acos()
    logits = theta.cos()
    for i, target in enumerate(label.tolist()):
        negatives = [c for c in range(NCLASSES) if c != target]
        hardest = sorted(negatives, key=lambda c: theta[i, c].item())[:k_top]
        logits[i, target] = torch.cos(theta[i, target] + margin)
        logits[i, hardest] = torch.cos(theta[i, hardest] - penalty)
    return torch.nn.functional.cross_entropy(loss_module.scale * logits, label)


@pytest.mark.parametrize("k_top", [1, 2, NCLASSES - 1, NCLASSES, NCLASSES + 1])
@pytest.mark.parametrize("margin, penalty", [(0.2, 0.06), (0.3, 0.09), (0.0, 0.0)])
def test_penalty_is_applied_from_the_start(margin, penalty, k_top):
    """The configured penalty reaches the k_top hardest negatives without update()."""
    torch.manual_seed(0)
    loss_module = ArcMarginProduct_intertopk_subcenter(
        nout=NOUT, nclasses=NCLASSES, K=K, margin=margin, mp=0.06, k_top=k_top
    )
    emb = torch.randn(6, NOUT)
    label = torch.randint(0, NCLASSES, (6,))

    loss, _, _ = loss_module(emb, label)

    expected = _expected_loss(loss_module, emb, label, margin, penalty, k_top)
    torch.testing.assert_close(loss, expected, atol=1e-4, rtol=1e-4)


def test_no_penalty_in_large_margin_fine_tuning():
    """do_lm turns the penalty off."""
    torch.manual_seed(0)
    loss_module = ArcMarginProduct_intertopk_subcenter(
        nout=NOUT, nclasses=NCLASSES, K=K, margin=0.5, mp=0.06, k_top=2, do_lm=True
    )
    emb = torch.randn(6, NOUT)
    label = torch.randint(0, NCLASSES, (6,))

    loss, _, _ = loss_module(emb, label)

    expected = _expected_loss(loss_module, emb, label, 0.5, 0.0, 0)
    torch.testing.assert_close(loss, expected, atol=1e-4, rtol=1e-4)
