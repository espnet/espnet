import numpy as np
import pytest
import torch

from espnet3.systems.snoar.inference import SNOAREnhancer, SNOARInferenceRunner
from espnet3.systems.snoar.src.backbone import save_net
from espnet3.systems.snoar.src.model import SNOARModel

from .conftest import tiny_net


def test_enhancer_auto_device(tmp_path, monkeypatch):
    model = SNOARModel("dnf", net=tiny_net(2))
    save_net(model.get_inference_net(), tmp_path / "m", {"readout": "dnf", "fs": 16000})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    enhancer = SNOAREnhancer(str(tmp_path / "m"), device="auto")
    assert enhancer.device == "cpu" and enhancer.readout == "dnf"
    y = enhancer(np.random.default_rng(0).normal(0, 0.1, 8000).astype(np.float32))
    assert y.shape == (8000,) and np.isfinite(y).all()
    with pytest.raises(FileNotFoundError, match="not an exported model"):
        SNOAREnhancer(str(tmp_path), device="auto")


def test_runner_rejects_batches():
    with pytest.raises(ValueError, match="one recording at a time"):
        SNOARInferenceRunner.prepare_model_inputs({"speech": [None, None]})
