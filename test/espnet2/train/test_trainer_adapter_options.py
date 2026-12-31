import logging

import torch

from espnet2.layers.create_adapter import create_adapter
from espnet2.train.trainer import check_adapter_options


def _model():
    model = torch.nn.ModuleDict(
        {"adapted": torch.nn.Linear(2, 2), "head": torch.nn.Linear(2, 2)}
    )
    model["adapted"].requires_grad_(False)
    create_adapter(
        model, "lora", {"rank": 1, "alpha": 1, "target_modules": ["adapted"]}
    )
    return model


def test_adapter_only_warns_about_unsaved_trainable_params(caplog):
    with caplog.at_level(logging.WARNING):
        check_adapter_options(_model(), "lora", True, "adapter_only")
    assert "head.weight" in caplog.text
    assert "lora_A" not in caplog.text


def test_no_warning_if_all_trainable_params_are_saved(caplog):
    model = _model()
    with caplog.at_level(logging.WARNING):
        check_adapter_options(model, "lora", True, "required_grad_only")
        check_adapter_options(model, "lora", False, "adapter_only")
        model["head"].requires_grad_(False)
        check_adapter_options(model, "lora", True, "adapter_only")
    assert caplog.text == ""
