from argparse import Namespace

import pytest

from espnet2.utils.sample_rate import frontend_sample_rate, parse_sample_rate


@pytest.mark.parametrize("rate", [8000, 8000.0, "8000", "8k"])
def test_parse_sample_rate(rate):
    parsed = parse_sample_rate(rate)
    assert parsed == 8000
    assert isinstance(parsed, int)


@pytest.mark.parametrize(
    "train_args, expected",
    [
        (Namespace(frontend_conf={"fs": "8k"}), 8000),
        (Namespace(frontend_conf={"fs": 24000}), 24000),
        (Namespace(frontend_conf={}), None),
        (Namespace(frontend_conf=None), None),
        (Namespace(), None),
        (None, None),
    ],
)
def test_frontend_sample_rate(train_args, expected):
    assert frontend_sample_rate(train_args) == expected
