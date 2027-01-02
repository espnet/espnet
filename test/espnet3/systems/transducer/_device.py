"""Where the Triton kernels of the tests run."""

import pytest
import torch

from espnet3.systems.transducer.src.kernels import are_kernels_available

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

needs_kernels = pytest.mark.skipif(
    not are_kernels_available(DEVICE),
    reason="needs triton and a GPU or its interpreter",
)
