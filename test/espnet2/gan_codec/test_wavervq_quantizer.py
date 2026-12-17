# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Check WaveRVQ gradients and preserve the shared quantizer's behavior."""

import copy

import pytest
import torch

from espnet2.gan_codec.shared.quantizer.residual_vq import ResidualVectorQuantizer
from espnet2.gan_codec.wavervq.quantizer import WaveRVQQuantizer


def make_quantizer(cls, codebook_dim, stages, dropout):
    return cls(
        dimension=4,
        codebook_dim=codebook_dim,
        n_q=stages,
        bins=8,
        kmeans_init=False,
        threshold_ema_dead_code=0,
        quantizer_dropout=dropout,
    )


@pytest.mark.parametrize("dropout", [False, 0.5])
@pytest.mark.parametrize("codebook_dim", [2, 4])
@pytest.mark.parametrize("stages", [1, 3])
def test_training_values_and_legacy_gradients(dropout, codebook_dim, stages):
    torch.manual_seed(19)
    legacy = make_quantizer(ResidualVectorQuantizer, codebook_dim, stages, dropout)
    wave = make_quantizer(WaveRVQQuantizer, codebook_dim, stages, dropout)
    wave.load_state_dict(copy.deepcopy(legacy.state_dict()), strict=True)
    original = torch.randn(4, 4, 8, requires_grad=True)
    audio = original.detach().clone().requires_grad_()
    rng = torch.get_rng_state()
    before = legacy(original, sample_rate=120, bandwidth=-1)
    torch.set_rng_state(rng)
    after = wave(audio, sample_rate=120, bandwidth=-1)
    for old, new in zip(before, after):
        torch.testing.assert_close(old, new)
    before[0].sum().backward()
    after[0].sum().backward()
    torch.testing.assert_close(original.grad, torch.ones_like(original))
    assert torch.isfinite(audio.grad).all()
    if codebook_dim == 2:
        for old_layer, new_layer in zip(legacy.vq.layers, wave.vq.layers):
            for name in ("project_in", "project_out"):
                old_grad = getattr(old_layer, name).weight.grad
                assert old_grad is None or not old_grad.any()
                new_grad = getattr(new_layer, name).weight.grad
                assert new_grad is not None and torch.isfinite(new_grad).all()
                assert new_grad.abs().sum() > 0
    elif not dropout:
        torch.testing.assert_close(audio.grad, torch.full_like(audio, stages))
    # EMA/codebook updates remain identical; only the reconstruction graph differs.
    for key, value in legacy.state_dict().items():
        torch.testing.assert_close(value, wave.state_dict()[key])


@pytest.mark.parametrize("dropout", [False, 0.5])
@pytest.mark.parametrize("codebook_dim", [2, 4])
@pytest.mark.parametrize("bandwidth", [-1, 0.72])
def test_checkpoint_and_evaluation_compatibility(dropout, codebook_dim, bandwidth):
    torch.manual_seed(23)
    legacy = make_quantizer(ResidualVectorQuantizer, codebook_dim, 3, dropout).eval()
    wave = make_quantizer(WaveRVQQuantizer, codebook_dim, 3, dropout).eval()
    wave.load_state_dict(legacy.state_dict(), strict=True)
    audio = torch.randn(2, 4, 8)
    with torch.no_grad():
        for old, new in zip(legacy(audio, 120, bandwidth), wave(audio, 120, bandwidth)):
            torch.testing.assert_close(old, new)
        codes = wave.encode(audio, 120, bandwidth)
        torch.testing.assert_close(codes, legacy.encode(audio, 120, bandwidth))
        torch.testing.assert_close(wave.decode(codes), legacy.decode(codes))
