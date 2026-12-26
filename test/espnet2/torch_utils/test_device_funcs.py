import dataclasses
from typing import NamedTuple

import pytest
import torch

from espnet2.speechlm.utils import data as speechlm_data
from espnet2.torch_utils.device_funcs import force_gatherable, to_device

x = torch.tensor(10)


@dataclasses.dataclass(frozen=True)
class Data:
    x: torch.Tensor


class Named(NamedTuple):
    x: torch.Tensor


@pytest.mark.parametrize(
    "obj",
    [x, x.numpy(), (x,), [x], {"x": [x]}, {x}, Data(x), Named(x), 23, 3.0, None],
)
def test_to_device(obj):
    to_device(obj, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Require cuda")
def test_to_device_cuda():
    obj = {"a": [torch.tensor([0, 1])]}
    obj2 = to_device(obj, "cuda")
    assert obj2["a"][0].device == torch.device("cuda:0")


@pytest.mark.parametrize(
    "obj",
    [x, x.numpy(), (x,), [x], {"x": x}, {x}, Data(x), Named(x), 23, 3.0, None],
)
def test_force_gatherable(obj):
    force_gatherable(obj, "cpu")


def test_force_gatherable_0dim_to_1dim():
    obj = {"a": [3]}
    obj2 = force_gatherable(obj, "cpu")
    assert obj2["a"][0].shape == (1,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Require cuda")
def test_force_gatherable_cuda():
    obj = {"a": [torch.tensor([0, 1])]}
    obj2 = force_gatherable(obj, "cuda")
    assert obj2["a"][0].device == torch.device("cuda:0")


@dataclasses.dataclass(frozen=True)
class OuterData:
    inner: Data


@dataclasses.dataclass(kw_only=True)
class KwOnlyData:
    x: torch.Tensor


@dataclasses.dataclass
class DerivedData:
    x: torch.Tensor
    numel: int = dataclasses.field(init=False)

    def __post_init__(self):
        self.numel = self.x.numel()


def test_to_device_nested_dataclass():
    nested = OuterData(inner=Data(torch.tensor([1.0], dtype=torch.float64)))
    out = to_device(nested, "cpu", dtype=torch.float32)
    assert isinstance(out, OuterData)
    assert isinstance(out.inner, Data)
    assert out.inner.x.dtype == torch.float32


def test_to_device_dataclass_non_leaf_tensor():
    leaf = torch.tensor([2.0], requires_grad=True)
    non_leaf = leaf * 3.0
    out = to_device(Data(non_leaf), "cpu")
    assert isinstance(out, Data)
    assert out.x.requires_grad
    out.x.sum().backward()
    assert torch.allclose(leaf.grad, torch.tensor([3.0]))


def test_to_device_dataclass_kw_only():
    obj = KwOnlyData(x=torch.tensor([1.0], dtype=torch.float64))
    out = to_device(obj, "cpu", dtype=torch.float32)
    assert isinstance(out, KwOnlyData)
    assert out.x.dtype == torch.float32


def test_to_device_dataclass_init_false():
    obj = DerivedData(x=torch.tensor([1.0, 2.0], dtype=torch.float64))
    out = to_device(obj, "cpu", dtype=torch.float32)
    assert isinstance(out, DerivedData)
    assert out.x.dtype == torch.float32
    assert out.numel == 2


def test_speechlm_uses_the_same_to_device():
    assert speechlm_data.to_device is to_device


def test_to_device_dataclass_keeps_init_false_value():
    @dataclasses.dataclass
    class Counted:
        x: torch.Tensor
        count: int = dataclasses.field(init=False, default=0)
        late: torch.Tensor = dataclasses.field(init=False)

    obj = Counted(torch.ones(1, dtype=torch.float64))
    out = to_device(obj, "cpu", dtype=torch.float32)
    assert not hasattr(out, "late")

    obj.count = 5
    obj.late = torch.ones(2, dtype=torch.float64)
    out = to_device(obj, "cpu", dtype=torch.float32)
    assert out.count == 5
    assert out.late.dtype == torch.float32
    assert obj.x.dtype == obj.late.dtype == torch.float64


def test_to_device_dataclass_does_not_call_the_constructor():
    @dataclasses.dataclass(init=False)
    class CustomInit:
        x: torch.Tensor

        def __init__(self, value):
            self.x = value

    @dataclasses.dataclass
    class RequiredInitVar:
        x: torch.Tensor
        scale: dataclasses.InitVar[int]

    x = torch.ones(1, dtype=torch.float64)
    for obj in (CustomInit(x), RequiredInitVar(x, 2)):
        out = to_device(obj, "cpu", dtype=torch.float32)
        assert type(out) is type(obj)
        assert out.x.dtype == torch.float32
        assert obj.x is x
