import multiprocessing
import sys

import numpy as np
import pytest
import torch.multiprocessing

from espnet2.utils.sized_dict import SizedDict, get_size


def test_get_size():
    d = {}
    x = np.random.randn(10)
    d["a"] = x
    size1 = sys.getsizeof(d)
    assert size1 + get_size(x) + get_size("a") == get_size(d)


def test_SizedDict_size():
    d = SizedDict()
    assert d.size == 0

    x = np.random.randn(10)
    d["a"] = x
    assert d.size == get_size(x) + sys.getsizeof("a")

    y = np.random.randn(10)
    d["b"] = y
    assert d.size == get_size(x) + get_size(y) + sys.getsizeof("a") + sys.getsizeof("b")

    # Overwrite
    z = np.random.randn(10)
    d["b"] = z
    assert d.size == get_size(x) + get_size(z) + sys.getsizeof("a") + sys.getsizeof("b")


def _set(d):
    d["a"][0] = 10


@pytest.mark.execution_timeout(5)
def test_SizedDict_shared():
    d = SizedDict(shared=True)
    x = torch.randn(10)
    d["a"] = x

    mp = multiprocessing.get_context("forkserver")
    p = mp.Process(target=_set, args=(d,))
    p.start()
    p.join()
    assert d["a"][0] == 10


def test_SizedDict_getitem():
    d = SizedDict(data={"a": 2, "b": 5, "c": 10})
    assert d["a"] == 2


def test_SizedDict_iter():
    d = SizedDict(data={"a": 2, "b": 5, "c": 10})
    assert list(iter(d)) == ["a", "b", "c"]


def test_SizedDict_contains():
    d = SizedDict(data={"a": 2, "b": 5, "c": 10})
    assert "a" in d


def test_SizedDict_len():
    d = SizedDict(data={"a": 2, "b": 5, "c": 10})
    assert len(d) == 3


def test_SizedDict_initial_data_size():
    # The tracked size must include the initial contents, matching a
    # dict built by inserting the same items one by one.
    x = np.random.randn(10)
    y = np.random.randn(10)
    d = SizedDict(data={"a": x, "b": y})
    expected = get_size(x) + get_size(y) + sys.getsizeof("a") + sys.getsizeof("b")
    assert d.size == expected

    # Deleting an initial item must not drive the size negative.
    del d["a"]
    assert d.size == get_size(y) + sys.getsizeof("b")


@pytest.mark.parametrize("shared", [False, True])
def test_SizedDict_view_delete_size(shared):
    # The Manager returns a serialized copy of the value, which can measure a
    # different size than the value that was inserted, so the size charged on
    # insertion is the one that has to be refunded on deletion.
    view = np.arange(10)[::2]
    d = SizedDict(shared=shared, data={"a": view})
    assert d.size == sys.getsizeof("a") + get_size(view)

    del d["a"]
    assert d.size == 0
    assert len(d) == 0


@pytest.mark.parametrize("shared", [False, True])
def test_SizedDict_overwrite_size(shared):
    d = SizedDict(shared=shared)
    d["a"] = np.arange(10)[::2]
    d["b"] = np.arange(4)

    # Overwriting has to refund exactly what the key was charged, so replacing
    # a view with a plain array leaves the size of the new value.
    d["a"] = np.arange(3)

    assert d.size == (
        sys.getsizeof("a")
        + get_size(np.arange(3))
        + sys.getsizeof("b")
        + get_size(np.arange(4))
    )

    del d["b"]
    assert d.size == sys.getsizeof("a") + get_size(np.arange(3))
