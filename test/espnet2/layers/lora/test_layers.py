"""Check the adapted layers against the formulas of the papers."""

import pytest
import torch
import torch.nn.functional as F

from espnet2.layers.lora import (
    DoraLinear,
    Embedding,
    Linear,
    PiSSALinear,
    SSVDLinear,
    SVFTLinear,
)


def _trained(cls, in_features=6, out_features=10, **kwargs):
    """Return a layer with changed adapter parameters, and its first weight."""
    torch.manual_seed(0)
    layer = cls(in_features, out_features, **kwargs)
    weight = layer.weight.detach().clone()
    layer.init_adapter()
    with torch.no_grad():
        for name, p in layer.named_parameters():
            if name not in ("weight", "bias"):
                p.add_(torch.randn_like(p) * 0.3)
    return layer, weight


def _check(layer, expected_weight):
    """Compare the output in train mode and in eval mode with the weight."""
    x = torch.randn(3, layer.in_features)
    expected = F.linear(x, expected_weight, layer.bias)
    for mode in (True, False):
        torch.testing.assert_close(layer.train(mode)(x), expected, atol=1e-5, rtol=0)


def test_lora():
    layer, weight = _trained(Linear, r=2, lora_alpha=6)
    _check(layer, weight + 3 * layer.lora_B @ layer.lora_A)


def test_dora():
    layer, weight = _trained(DoraLinear, r=2, lora_alpha=6)
    v = weight + 3 * layer.lora_B @ layer.lora_A
    _check(layer, layer.lora_m * v / v.norm(dim=1, keepdim=True))


def test_dora_starts_from_the_row_norms():
    layer = DoraLinear(6, 10, r=2)
    layer.init_adapter()
    torch.testing.assert_close(layer.lora_m[:, 0], layer.weight.norm(dim=1))


def test_dora_uses_one_dropout_mask():
    layer, weight = _trained(DoraLinear, r=2, lora_dropout=0.5)
    x = torch.randn(3, 6)
    torch.manual_seed(1)
    y = layer(x)
    torch.manual_seed(1)
    dropped = layer.lora_dropout(x)
    v = weight + layer.lora_B @ layer.lora_A * layer.scaling
    adapted = layer.lora_m * v / v.norm(dim=1, keepdim=True)
    expected = F.linear(x, weight, layer.bias) + F.linear(dropped, adapted - weight)
    torch.testing.assert_close(y, expected)


def test_dora_computes_the_eval_weight_once_and_again_after_a_change(monkeypatch):
    layer, _ = _trained(DoraLinear, r=2)
    calls = []
    delta = layer.delta
    monkeypatch.setattr(layer, "delta", lambda: calls.append(1) or delta())
    x = torch.randn(3, 6)

    def check():
        """Compare eval mode with train mode, which keeps nothing."""
        y = layer.eval()(x)
        calls.clear()
        layer(x)
        assert not calls
        torch.testing.assert_close(y, layer.train()(x))

    check()
    with torch.no_grad():  # an update of the optimizer
        layer.lora_B.add_(1.0)
        layer.lora_m.mul_(2.0)
    check()

    layer.eval()(x)
    other, _ = _trained(DoraLinear, r=2)
    layer.load_state_dict(other.state_dict())
    torch.testing.assert_close(layer(x), other(x))
    layer.double()
    torch.testing.assert_close(layer(x.double()), other.double()(x.double()))


def test_pissa():
    layer, weight = _trained(PiSSALinear, r=2, lora_alpha=6)
    u, s, v = torch.linalg.svd(weight, full_matrices=False)
    top = u[:, :2] @ torch.diag(s[:2]) @ v[:2]
    _check(layer, weight + 3 * (layer.lora_B @ layer.lora_A - top))


@pytest.mark.parametrize("off_diag", [0, 1, 2])
@pytest.mark.parametrize("size", [(6, 10), (10, 6)])
def test_svft(size, off_diag):
    layer, weight = _trained(SVFTLinear, *size, off_diag=off_diag)
    # Each entry of the band is used once.
    band = {(i, j) for i in range(6) for j in range(6) if abs(i - j) <= off_diag}
    used = list(zip(layer.band_row.tolist(), layer.band_col.tolist()))
    assert set(used) == band and len(used) == len(band)
    m = torch.zeros(6, 6)
    for (i, j), value in zip(used, layer.m_entries):
        m[i, j] = value
    u, _, v = torch.linalg.svd(weight, full_matrices=False)
    _check(layer, weight + u @ m @ v * torch.sigmoid(layer.gate))


@pytest.mark.parametrize("rotation_map", ["linear", "cayley"])
@pytest.mark.parametrize("size", [(6, 10), (10, 6)])
def test_ssvd(size, rotation_map):
    layer, weight = _trained(
        SSVDLinear, *size, rotation_ratio=0.5, rotation_map=rotation_map
    )
    wide = size[0] > size[1]
    u, s, v = torch.linalg.svd(weight.T if wide else weight, full_matrices=False)
    step = torch.zeros(6, 6)
    step[tuple(layer.K_triu_idx)] = -layer.K_vec.detach()
    step = step - step.T
    eye = torch.eye(6)
    rotation = eye + 2 * step
    if rotation_map == "cayley":
        rotation = torch.linalg.solve(eye - step, eye + step)
        torch.testing.assert_close(rotation @ rotation.T, eye, atol=1e-5, rtol=0)
    sigma = s + F.pad(layer.s * torch.sigmoid(layer.gate), (0, 3))
    expected = u @ torch.diag(sigma) @ rotation @ v
    _check(layer, expected.T if wide else expected)


def test_embedding():
    torch.manual_seed(0)
    layer = Embedding(5, 4, r=2, lora_alpha=6, padding_idx=0)
    weight = layer.weight.detach().clone()
    torch.nn.init.normal_(layer.lora_A)
    x = torch.tensor([[0, 1], [4, 2]])
    expected = (weight + 3 * (layer.lora_B @ layer.lora_A).T)[x]
    for mode in (True, False):
        torch.testing.assert_close(layer.train(mode)(x), expected)


@pytest.mark.parametrize(
    "cls,kwargs",
    [
        (Linear, {"r": 0}),
        (DoraLinear, {"r": 0}),
        (PiSSALinear, {"r": 0}),
        (SVFTLinear, {"off_diag": -1}),
        (SSVDLinear, {}),
        (SSVDLinear, {"r": 7}),
        (SSVDLinear, {"rotation_ratio": 0.0}),
        (SSVDLinear, {"rotation_ratio": 0.1}),
        (SSVDLinear, {"rotation_ratio": 1.5}),
        (SSVDLinear, {"r": 2, "rotation_map": "expm"}),
    ],
)
def test_invalid_options(cls, kwargs):
    with pytest.raises(ValueError):
        cls(6, 10, **kwargs)
