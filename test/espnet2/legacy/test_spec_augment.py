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


def test_check_kwargs_accepts_any_keyword_with_var_keyword():
    from espnet2.legacy.utils.check_kwargs import check_kwargs

    def augment(x, **options):
        return x

    def fixed(x, scale=1):
        return x

    check_kwargs(augment, {"scale": 2, "shift": 1})
    check_kwargs(fixed, {"scale": 2})
    with pytest.raises(TypeError, match="unexpected keyword argument 'shift'"):
        check_kwargs(fixed, {"shift": 1})


def test_check_kwargs_names_the_caller_and_skips_builtins():
    from espnet2.legacy.utils.check_kwargs import check_kwargs

    def fixed(x, scale=1):
        return x

    with pytest.raises(TypeError, match=r"^Scale\(\) got an unexpected"):
        check_kwargs(fixed, {"shift": 1}, name="Scale")
    # min has no inspectable signature, so nothing can be checked.
    check_kwargs(min, {"anything": 1})
