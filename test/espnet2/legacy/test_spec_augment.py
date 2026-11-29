import numpy as np
import pytest

from espnet2.legacy.transform.spec_augment import FreqMask, TimeMask
from espnet2.legacy.transform.transformation import Transformation


def test_time_mask_through_transformation():
    transform = Transformation(
        {"process": [{"type": "time_mask", "T": 5, "n_mask": 1}], "mode": "sequential"}
    )
    x = np.ones((50, 8), dtype=np.float32)
    (y,) = transform([x], train=True)
    assert y.shape == x.shape
    assert (y == 0).any(axis=1).sum() <= 5


def test_freq_mask_eval_returns_input():
    x = np.ones((50, 8), dtype=np.float32)
    y = FreqMask(F=3, n_mask=1)(x, train=False)
    np.testing.assert_array_equal(y, x)


def test_unexpected_kwarg_raises_type_error():
    with pytest.raises(TypeError, match="unexpected keyword argument 'width'"):
        TimeMask(width=5)
