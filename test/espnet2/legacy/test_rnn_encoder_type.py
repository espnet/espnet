"""The RNN type that Encoder and MaskEstimator derive from their etype string.

They strip a "vgg" prefix and a "p" suffix. lstrip("vgg") strips any of the
characters v and g, which turned "gru" into "ru".
"""

import logging

import numpy as np
import pytest

from espnet2.enh.layers.mask_estimator import MaskEstimator
from espnet2.legacy.nets.pytorch_backend.rnn.encoders import Encoder


@pytest.mark.parametrize(
    "etype, typ",
    [
        ("gru", "gru"),
        ("grup", "gru"),
        ("bgru", "bgru"),
        ("vggblstmp", "blstm"),
        ("vgggru", "gru"),
    ],
)
def test_encoder_rnn_type(etype, typ, caplog):
    with caplog.at_level(logging.ERROR):
        encoder = Encoder(
            etype,
            idim=8,
            elayers=1,
            eunits=4,
            eprojs=4,
            subsample=np.ones(2, dtype=np.int64),
            dropout=0.0,
        )
    assert encoder.enc[-1].typ == typ
    assert "appropriate encoder architecture" not in caplog.text


@pytest.mark.parametrize("mask_type, typ", [("gru", "gru"), ("blstmp", "blstm")])
def test_mask_estimator_rnn_type(mask_type, typ):
    estimator = MaskEstimator(
        mask_type, idim=8, layers=1, units=4, projs=4, dropout=0.0
    )
    assert estimator.brnn.typ == typ
