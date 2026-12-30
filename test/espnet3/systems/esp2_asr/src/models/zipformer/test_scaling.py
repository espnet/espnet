import pytest
import torch

from espnet3.systems.esp2_asr.src.models.zipformer.scaling import (
    ActivationDropoutAndLinear,
    Balancer,
    PiecewiseLinear,
    ScheduledFloat,
    SwooshL,
    SwooshR,
    Whiten,
    swoosh_l_forward_and_deriv,
    swoosh_r_forward_and_deriv,
)


def _reference_swoosh_l(x):
    return torch.nn.functional.softplus(x - 4.0) - 0.08 * x - 0.035


def _reference_swoosh_r(x):
    return torch.nn.functional.softplus(x - 1.0) - 0.08 * x - 0.313261687


@pytest.mark.parametrize(
    "module,reference",
    [(SwooshL(), _reference_swoosh_l), (SwooshR(), _reference_swoosh_r)],
)
def test_swoosh_forward_and_quantized_gradient(module, reference):
    x = torch.linspace(-10, 12, 2001, requires_grad=True)
    y = module(x)
    assert torch.allclose(y, reference(x), atol=1e-5)
    y.sum().backward()
    expected = torch.autograd.grad(reference(x).sum(), x)[0]
    # The derivative is stored in 8 bits with stochastic rounding.
    assert torch.allclose(x.grad, expected, atol=0.01)
    with torch.no_grad():
        assert torch.allclose(module(x), reference(x), atol=1e-5)


@pytest.mark.parametrize(
    "fn,reference",
    [
        (swoosh_l_forward_and_deriv, _reference_swoosh_l),
        (swoosh_r_forward_and_deriv, _reference_swoosh_r),
    ],
)
def test_swoosh_forward_and_deriv_matches_autograd(fn, reference):
    x = torch.linspace(-8, 8, 101, requires_grad=True)
    y, deriv = fn(x.detach())
    assert torch.allclose(y, reference(x), atol=1e-5)
    assert torch.allclose(
        deriv, torch.autograd.grad(reference(x).sum(), x)[0], atol=1e-5
    )


def test_activation_dropout_and_linear_matches_the_unfused_version():
    torch.manual_seed(0)
    module = ActivationDropoutAndLinear(6, 4, dropout_p=0.0, initial_scale=0.5)
    x = torch.randn(5, 3, 6, requires_grad=True)
    expected = torch.nn.functional.linear(
        _reference_swoosh_l(x), module.weight, module.bias
    )
    module.train()
    out = module(x)
    assert torch.allclose(out, expected, atol=1e-5)
    out.sum().backward()
    assert x.grad is not None and module.weight.grad is not None
    module.eval()
    assert torch.allclose(module(x), expected, atol=1e-5)


def test_scheduled_float_interpolates_and_uses_default_without_batch_count():
    sched = ScheduledFloat((0.0, 0.3), (20000.0, 0.1), default=0.25)
    assert float(sched) == pytest.approx(0.25)  # no batch count -> default
    sched.batch_count = 10000.0
    assert float(sched) == pytest.approx(0.2)
    sched.batch_count = 50000.0
    assert float(sched) == pytest.approx(0.1)
    assert PiecewiseLinear((0, 1.0), (10, 3.0))(5) == pytest.approx(2.0)


def test_balancer_and_whiten_are_identity_in_the_forward_pass():
    x = torch.randn(7, 2, 8, requires_grad=True)
    balancer = Balancer(8, channel_dim=-1, min_positive=0.05, prob=1.0).train()
    whiten = Whiten(
        num_groups=1,
        whitening_limit=5.0,
        prob=(1.0, 1.0),
        grad_scale=0.01,
    ).train()
    assert torch.equal(balancer(x), x)
    assert torch.equal(whiten(x), x)
    (balancer(x).sum() + whiten(x).sum()).backward()
    assert torch.isfinite(x.grad).all()
