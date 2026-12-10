"""Unit tests for `espnet3.systems.speechlm.src.utils.data_utils`."""

from dataclasses import dataclass

import numpy as np
import pytest
import torch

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
