import pytest
import torch

from espnet2.legacy.nets.pytorch_backend.nets_utils import make_pad_mask
from espnet2.ssl.utils.mask import Masking


@pytest.mark.parametrize("mask_selection", ["static", "uniform", "normal", "poisson"])
def test_masking_excludes_padding(mask_selection):
    torch.manual_seed(0)
    padding_mask = make_pad_mask(torch.tensor([40, 25]))
    masking = Masking(
        4, mask_prob=0.5, mask_length=4, mask_selection=mask_selection, mask_other=1.0
    )

    _, mask_info = masking(torch.randn(2, 40, 4), padding_mask)

    mask_m, mask_u = mask_info["mask_m"], mask_info["mask_u"]
    assert mask_m.any()
    assert not (mask_m & padding_mask).any()
    assert not (mask_u & padding_mask).any()
    assert torch.equal(mask_m | mask_u, ~padding_mask)


def test_masking_without_padding():
    torch.manual_seed(0)
    _, mask_info = Masking(4, mask_prob=0.5, mask_length=4)(torch.randn(2, 40, 4), None)

    assert mask_info["mask_m"].any()
    assert torch.equal(mask_info["mask_u"], ~mask_info["mask_m"])


def test_masking_rejects_unknown_selection():
    masking = Masking(4, mask_prob=0.5, mask_length=4, mask_selection="gamma")
    with pytest.raises(Exception, match="unknown mask selection"):
        masking(torch.randn(2, 40, 4), None)
