"""Unit tests for `espnet3.systems.speechlm.src.dataloader.batch`."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("sortedcontainers")

from espnet3.systems.speechlm.src.dataloader import batch as batch_mod  # noqa: E402
from espnet3.systems.speechlm.src.dataloader.batch import (  # noqa: E402
    _bfd_worker,
    _current_accelerator_device,
    _diverse_bfd_worker,
    batchfy,
    batchfy_bucket,
    batchfy_pack,
    synchronize_batches,
)


def test_batchfy_bucket_respects_token_budget():
    lengths = {"a": 10, "b": 15, "c": 20, "d": 25}
    batches = batchfy_bucket(list(lengths), lengths, batch_token=40)
    assert sorted(k for batch in batches for k in batch) == ["a", "b", "c", "d"]
    for batch in batches:
        assert max(lengths[k] for k in batch) * len(batch) <= 40

    assert batchfy_bucket([], {}, batch_token=100) == []
    assert batchfy_bucket(["x"], {"x": 50}, batch_token=100) == [["x"]]


def test_bfd_and_diverse_bfd_workers():
    assert _bfd_worker([], batch_token=100) == []
    assert _diverse_bfd_worker([], batch_token=100) == []

    items = [(30, "a"), (20, "b"), (15, "c"), (10, "d"), (25, "e")]
    for worker in (_bfd_worker, _diverse_bfd_worker):
        batches = worker(items, batch_token=50)
        flat = {(ln, k) for b in batches for ln, k in b}
        assert flat == set(items)
        for b in batches:
            assert sum(ln for ln, _ in b) <= 50

    b1 = _diverse_bfd_worker([(i, f"k{i}") for i in range(1, 21)], batch_token=50)
    b2 = _diverse_bfd_worker([(i, f"k{i}") for i in range(1, 21)], batch_token=50)
    assert b1 == b2


def test_batchfy_pack_packs_all_items_within_budget():
    lengths = {f"u{i}": 10 + (i % 5) * 5 for i in range(25)}
    batches = batchfy_pack(list(lengths), lengths, batch_token=40)
    assert sorted(k for batch in batches for k in batch) == sorted(lengths)
    for batch in batches:
        assert sum(lengths[k] for k in batch) <= 40


def test_batchfy_discards_oversized_and_rejects_bad_method():
    lengths = {"ok": 10, "too_long": 50}
    batches = batchfy(["ok", "too_long"], lengths, batch_token=20, batch_method="pack")
    assert batches == [["ok"]]

    bucket_batches = batchfy(["ok"], lengths, batch_token=20, batch_method="bucket")
    assert bucket_batches == [["ok"]]

    assert batchfy(["too_long"], lengths, batch_token=20, batch_method="bucket") == []

    with pytest.raises(ValueError, match="Invalid batch_method"):
        batchfy(["ok"], lengths, batch_token=20, batch_method="invalid")


@contextmanager
def _fake_dist(counts):
    def _all_gather(output_list, input_tensor):
        assert len(output_list) == len(counts)
        for out, count in zip(output_list, counts):
            out.fill_(count)

    with (
        patch.object(batch_mod.dist, "is_initialized", return_value=True),
        patch.object(
            batch_mod, "_current_accelerator_device", return_value=torch.device("cpu")
        ),
        patch.object(batch_mod.dist, "get_world_size", return_value=len(counts)),
        patch.object(batch_mod.dist, "all_gather", side_effect=_all_gather),
    ):
        yield


def test_synchronize_batches_paths():
    batches = [["a"], ["b"]]
    with patch.object(batch_mod.dist, "is_initialized", return_value=False):
        assert synchronize_batches(batches) == batches

    with (
        patch.object(batch_mod.dist, "is_initialized", return_value=True),
        patch.object(batch_mod, "_current_accelerator_device", return_value=None),
        pytest.raises(RuntimeError, match="requires an accelerator"),
    ):
        synchronize_batches(batches)

    with _fake_dist([2, 5]):
        padded = synchronize_batches(batches)
    assert len(padded) == 5
    assert padded[:2] == batches

    with _fake_dist([2, 0]), pytest.raises(RuntimeError, match="rank with no batches"):
        synchronize_batches(batches)

    with _fake_dist([0, 0]):
        assert synchronize_batches([]) == []


def test_current_accelerator_device(monkeypatch):
    fake_avail = SimpleNamespace(
        is_available=lambda: True, current_accelerator=lambda: torch.device("cpu")
    )
    monkeypatch.setattr(torch, "accelerator", fake_avail, raising=False)
    assert _current_accelerator_device() == torch.device("cpu")

    monkeypatch.setattr(
        torch, "accelerator", SimpleNamespace(is_available=lambda: False), raising=False
    )
    assert _current_accelerator_device() is None

    monkeypatch.delattr(torch, "accelerator", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _current_accelerator_device() == torch.device("cuda")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _current_accelerator_device() is None
