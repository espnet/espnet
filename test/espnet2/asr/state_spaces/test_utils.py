from collections import OrderedDict

import pytest

from espnet2.asr.state_spaces.utils import get_class


def test_get_class_returns_target():
    assert get_class({"od": "collections.OrderedDict"}, "od") is OrderedDict


def test_get_class_missing_key():
    with pytest.raises(KeyError):
        get_class({"od": "collections.OrderedDict"}, "missing")
