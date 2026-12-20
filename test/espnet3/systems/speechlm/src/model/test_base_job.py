"""Unit tests for `espnet3.systems.speechlm.src.model.base_job`."""

import pytest
import torch.nn as nn

from espnet3.systems.speechlm.src.model import _all_job_types
from espnet3.systems.speechlm.src.model.base_job import BaseJobTemplate


def test_base_job_template_is_abstract():
    with pytest.raises(TypeError):
        BaseJobTemplate({})


def test_concrete_base_job_subclass_and_registry():
    class _StubJob(BaseJobTemplate):
        def build_preprocessor(self, *, augment: bool = True):
            return lambda x: x

        def build_model(self) -> nn.Module:
            return nn.Linear(2, 2)

    job = _StubJob({"key": "value"}, is_train=False)
    assert job.config == {"key": "value"}
    assert job.is_train is False
    assert callable(job.build_preprocessor())
    assert isinstance(job.build_model(), nn.Module)
    assert "speechlm" in _all_job_types
