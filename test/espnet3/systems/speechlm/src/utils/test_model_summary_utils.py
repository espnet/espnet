"""Unit tests for `espnet3.systems.speechlm.src.utils.model_summary_utils`."""

import torch

from espnet3.systems.speechlm.src.utils.model_summary_utils import model_summary


def test_model_summary_reports_params_and_size():
    summary = model_summary(torch.nn.Linear(32, 32))
    assert "Class Name: Linear" in summary
    assert "Total Number of model parameters: 1.06 K" in summary
    assert "Number of trainable parameters: 1.06 K (100.0%)" in summary
    assert "Size: 4.22 KB" in summary


def test_model_summary_reports_frozen_parameters():
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
    for param in model[0].parameters():
        param.requires_grad = False
    summary = model_summary(model)
    assert "Class Name: Sequential" in summary
    assert "Number of trainable parameters: 36.00" in summary
    assert "(33.3%)" in summary
