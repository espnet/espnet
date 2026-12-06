"""Unit tests for `espnet3.systems.speechlm.src.dataloader.batch`."""

import pytest

pytest.importorskip("sortedcontainers")

from espnet3.systems.speechlm.src.dataloader.batch import (  # noqa: E402
    batchfy,
    batchfy_bucket,
    batchfy_pack,
)


def test_batchfy_bucket_respects_token_budget():
    lengths = {"a": 10, "b": 15, "c": 20, "d": 25}
    batches = batchfy_bucket(list(lengths), lengths, batch_token=40)
    assert sorted(k for batch in batches for k in batch) == ["a", "b", "c", "d"]
    for batch in batches:
        assert max(lengths[k] for k in batch) * len(batch) <= 40


def test_batchfy_pack_packs_all_items_within_budget():
    lengths = {f"u{i}": 10 + (i % 5) * 5 for i in range(6)}
    batches = batchfy_pack(list(lengths), lengths, batch_token=40)
    assert sorted(k for batch in batches for k in batch) == sorted(lengths)
    for batch in batches:
        assert sum(lengths[k] for k in batch) <= 40


def test_batchfy_discards_oversized_and_rejects_bad_method():
    lengths = {"ok": 10, "too_long": 50}
    batches = batchfy(["ok", "too_long"], lengths, batch_token=20, batch_method="pack")
    assert batches == [["ok"]]

    with pytest.raises(ValueError, match="Invalid batch_method"):
        batchfy(["ok"], lengths, batch_token=20, batch_method="invalid")
