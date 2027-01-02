"""Unit tests for `espnet3.systems.speechlm.src.utils.data_utils`."""

import inspect
from dataclasses import dataclass, field

import numpy as np
import pytest
import torch

from espnet2.torch_utils import device_funcs
from espnet3.systems.speechlm.src.utils.data_utils import pad_list, to_device


def test_pad_list_pads_and_tracks_lengths():
    padded, lengths = pad_list(
        [np.array([[1.0, 2.0]], dtype=np.float32), torch.ones(3, 2)],
        pad_value=-1.0,
    )
    assert padded.shape == (2, 3, 2)
    assert lengths.tolist() == [1, 3]
    assert padded[0, 2, 0].item() == -1.0

    with pytest.raises(ValueError, match="Empty"):
        pad_list([])
    with pytest.raises(TypeError, match="Expected numpy array"):
        pad_list(["bad"])
    with pytest.raises(ValueError, match="same shape"):
        pad_list([torch.zeros(2, 3), torch.zeros(2, 4)])


def test_to_device_preserves_int_dtype_and_nested_containers():
    @dataclass
    class _Pack:
        floats: torch.Tensor
        ints: torch.Tensor

    nested = {
        "pack": _Pack(
            torch.ones(2, dtype=torch.float32), torch.ones(2, dtype=torch.long)
        ),
        "arr": np.zeros(3, dtype=np.float32),
        "text": "unchanged",
    }
    moved = to_device(nested, device="cpu", dtype=torch.bfloat16)
    assert moved["pack"].floats.dtype == torch.bfloat16
    assert moved["pack"].ints.dtype == torch.long
    assert moved["arr"].dtype == torch.bfloat16
    assert moved["text"] == "unchanged"


def test_to_device_is_a_copy_of_the_espnet2_function():
    """This package must not import espnet2, so keep the two bodies the same."""

    def body(func):
        return inspect.getsource(func).split('"""')[2]

    assert body(to_device) == body(device_funcs.to_device)


def test_to_device_rebuilds_dataclasses_by_field():
    @dataclass(kw_only=True)
    class _Inner:
        x: torch.Tensor
        size: int = field(init=False)

        def __post_init__(self):
            self.size = self.x.numel()

    @dataclass
    class _Outer:
        inner: _Inner

    leaf = torch.ones(2, requires_grad=True)
    moved = to_device(_Outer(_Inner(x=leaf * 3)), device="cpu", dtype=torch.float64)
    assert isinstance(moved.inner, _Inner)
    assert moved.inner.x.dtype == torch.float64
    assert moved.inner.size == 2
    moved.inner.x.sum().backward()
    torch.testing.assert_close(leaf.grad, torch.full((2,), 3.0))
