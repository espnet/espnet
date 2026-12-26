import pytest
import torch

from espnet2.gan_codec.shared.loss.loss_balancer import Balancer


@pytest.mark.parametrize("per_batch_item", [True, False])
def test_balancer_divides_losses_by_gradient_norm_silently(per_batch_item, capsys):
    audio = torch.zeros(2, 1, 4, requires_grad=True)
    losses = {"a": 3.0 * audio.sum() + 1.0, "b": 5.0 * audio.sum() + 1.0}
    # The first call of the moving average scales the norm by (1 - ema_decay).
    balancer = Balancer(ema_decay=0.5, per_batch_item=per_batch_item)

    balanced, stats = balancer(losses, audio)

    # The gradient is constant, so its norm is value * sqrt(number of elements).
    size = 4 if per_batch_item else 8
    for name, value in (("a", 3.0), ("b", 5.0)):
        norm = value * size**0.5
        assert stats[f"{name}_norm"] == pytest.approx(norm)
        assert balanced[name].item() == pytest.approx(1.0 / (0.5 * norm))
    assert capsys.readouterr().out == ""
