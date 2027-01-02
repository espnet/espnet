"""A learner checkpoint's RNG state loads with weights_only=True."""

import numpy as np
import torch

from espnet2.rl.trainer.state import capture_rng_state, restore_rng_state
from espnet2.torch_utils.safe_torch_load import safe_torch_load


def test_rng_state_round_trips_through_a_safe_load(tmp_path):
    np.random.seed(3)
    torch.save({"rng": capture_rng_state("cpu")}, tmp_path / "state.pth")
    expected = np.random.rand(4)
    restore_rng_state(safe_torch_load(tmp_path / "state.pth")["rng"], "cpu")
    assert np.array_equal(np.random.rand(4), expected)
