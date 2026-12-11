import pytest
import torch
from typeguard import TypeCheckError

from espnet2.s2st.losses.ctc_loss import S2STCTCLoss


def test_s2st_ctc_loss_forward():
    loss_fn = S2STCTCLoss(weight=0.5)
    assert loss_fn.weight == 0.5
    loss = torch.tensor(1.25)
    out = loss_fn(loss)
    assert torch.equal(out, loss)


def test_s2st_ctc_loss_invalid_weight():
    with pytest.raises(TypeCheckError):
        S2STCTCLoss(weight="invalid")
