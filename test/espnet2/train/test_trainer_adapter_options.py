import dataclasses
import logging

import pytest
import torch

from espnet2.layers.create_adapter import create_adapter
from espnet2.train.abs_espnet_model import AbsESPnetModel
from espnet2.train.distributed_utils import DistributedOption
from espnet2.train.trainer import Trainer, check_adapter_options
from test.espnet2.train.test_trainer import ToyIterFactory, _options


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


class AdaptedModel(AbsESPnetModel):
    def __init__(self, adapter_type):
        super().__init__()
        torch.manual_seed(0)
        self.layer = torch.nn.Linear(2, 3).requires_grad_(False)
        conf = {"rank": 2, "alpha": 2, "target_modules": ["layer"]}
        create_adapter(self, "lora", {"adapter_type": adapter_type, **conf})

    def forward(self, x, **kwargs):
        loss = (self.layer(x) - 1).square().mean()
        return loss, {"loss": loss.detach()}, torch.tensor(1.0)

    def collect_feats(self, **batch):
        return {}


def _train(output_dir, adapter_type, max_epoch, **options):
    model = AdaptedModel(adapter_type)
    params = [p for p in model.parameters() if p.requires_grad]
    Trainer.run(
        model=model,
        optimizers=[torch.optim.Adam(params, lr=0.1)],
        schedulers=[None],
        train_iter_factory=ToyIterFactory(),
        valid_iter_factory=ToyIterFactory(),
        plot_attention_iter_factory=None,
        trainer_options=dataclasses.replace(
            _options(output_dir, max_epoch, resume=True, patience=None),
            use_adapter=True,
            keep_nbest_models=10,
            **options,
        ),
        distributed_option=DistributedOption(),
    )
    return model.eval()


@pytest.mark.parametrize("save_strategy", ["all", "adapter_only", "required_grad_only"])
@pytest.mark.parametrize("adapter_type", ["lora", "dora", "pissa", "svft", "ssvd"])
def test_stop_and_resume_twice(tmp_path, adapter_type, save_strategy):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    expected = _train(tmp_path / "a", adapter_type, 6, save_strategy=save_strategy)
    for max_epoch in (2, 4, 6):
        model = _train(
            tmp_path / "b", adapter_type, max_epoch, save_strategy=save_strategy
        )
    for name, value in expected.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value)
    # The last checkpoint gives the trained model.
    loaded = AdaptedModel(adapter_type)
    loaded.load_state_dict(torch.load(tmp_path / "b" / "6epoch.pth"), strict=False)
    x = torch.randn(4, 2)
    torch.testing.assert_close(loaded.layer(x), model.layer(x))


def test_adapter_is_computed_before_training(tmp_path):
    """DistributedDataParallel needs it to give all ranks the same adapter."""
    model = _train(tmp_path, "pissa", max_epoch=0)
    assert model.layer.pissa_initialized
