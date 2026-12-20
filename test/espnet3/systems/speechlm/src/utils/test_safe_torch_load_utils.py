"""Unit tests for `espnet3.systems.speechlm.src.utils.safe_torch_load_utils`."""

import pytest
import torch

from espnet3.systems.speechlm.src.utils.safe_torch_load_utils import (
    UnsafeLoadRefusedError,
    safe_torch_load,
)


class _CustomPayload:
    def __init__(self, value: int):
        self.value = value


def test_safe_torch_load_weights_only_succeeds(tmp_path):
    path = tmp_path / "weights.pt"
    torch.save({"w": torch.tensor([1.0, 2.0])}, path)
    loaded = safe_torch_load(path, map_location="cpu")
    assert torch.equal(loaded["w"], torch.tensor([1.0, 2.0]))


def test_safe_torch_load_refuses_unsafe_without_opt_in(tmp_path, monkeypatch):
    path = tmp_path / "custom.pt"
    torch.save(_CustomPayload(7), path)
    monkeypatch.delenv("ESPNET_ALLOW_UNSAFE_TORCH_LOAD", raising=False)
    monkeypatch.setattr(
        "espnet3.systems.speechlm.src.utils.safe_torch_load_utils._confirm_unsafe_interactively",
        lambda _: False,
    )
    with pytest.raises(UnsafeLoadRefusedError):
        safe_torch_load(path, map_location="cpu")

    monkeypatch.setenv("ESPNET_ALLOW_UNSAFE_TORCH_LOAD", "1")
    with pytest.warns(UserWarning, match="unsafe fallback"):
        loaded = safe_torch_load(path, map_location="cpu")
    assert loaded.value == 7


def test_safe_torch_load_propagates_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        safe_torch_load(tmp_path / "does_not_exist.pt")
