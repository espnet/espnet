"""Unit tests for the WAXAL Lusoga recipe's text normalization and filters.

They pin the agreed rules (dataset/filters.py) on small hand-written
transcripts, so no corpus or network is needed. The end-to-end check, that
create_dataset reproduces the agreed data versions, needs the corpus and is
run by hand.
"""

import pytest

from egs3.waxal_lusoga.esp2_asr.dataset import filters


@pytest.mark.parametrize(
    "raw, expected",
    [
        # Every apostrophe variant becomes ' and is kept inside a word.
        ("N’esaati n‘esaati n`esaati nʼesaati", "n'esaati n'esaati n'esaati n'esaati"),
        # Apostrophes not inside a word are punctuation.
        ("'kale' mwana'", "kale mwana"),
        # Hyphens and other punctuation become a space; spaces collapse.
        ("ye-ye,  bali!", "ye ye bali"),
        # Numbers stay as digits; NFC + lowercase.
        ("COVIDI 19 mu 1925", "covidi 19 mu 1925"),
        ("é", "é"),
        (None, ""),
    ],
)
def test_normalize(raw, expected):
    assert filters.normalize(raw) == expected


@pytest.mark.parametrize(
    "raw, kinds",
    [
        ("omwana ali", []),
        ("omwana <unk> ali", ["angle bracket"]),
        ("omwana (child) ali", ["bracketed gloss"]),
        ("bali bali x4", ["multiplier"]),
        ("bali ×4", ["multiplier"]),
        ("volume too low", ["English note"]),
        # A letter x inside a word is not a multiplier.
        ("taxi 4", []),
    ],
)
def test_get_tag_reasons(raw, kinds):
    assert [r.split(":")[0] for r in filters.get_tag_reasons(raw)] == kinds


@pytest.mark.parametrize(
    "norm, kinds",
    [
        ("covidi 19 mu 1925", []),
        ("bali bali", []),  # repeated words are natural speech
        ("qatari xylo", []),  # q and x are in the alphabet
        ("0mwala", ["word mixes digits and letters"]),
        ("omusaadha è", ["character outside a-z ' space 0-9"]),
    ],
)
def test_get_char_reasons(norm, kinds):
    assert [r.split(":")[0] for r in filters.get_char_reasons(norm)] == kinds


def test_get_rate_reason_band_is_inclusive():
    assert filters.get_rate_reason(3.83, 3.83, 15.34) is None
    assert filters.get_rate_reason(15.34, 3.83, 15.34) is None
    assert filters.get_rate_reason(3.82, 3.83, 15.34).startswith("speaking rate below")
    assert filters.get_rate_reason(15.35, 3.83, 15.34).startswith("speaking rate above")


def test_parse_id_number_orders_numerically():
    ids = ["sog_10000", "sog_9998", "sog_3063"]
    assert sorted(ids, key=filters.parse_id_number) == [
        "sog_3063",
        "sog_9998",
        "sog_10000",
    ]
