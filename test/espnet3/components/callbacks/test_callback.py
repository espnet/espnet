from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn
from hydra.utils import instantiate
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    TQDMProgressBar,
)
from omegaconf import OmegaConf

from espnet3.components.callbacks.default_callbacks import (
    AverageCheckpointsCallback,
    BestCheckpointLink,
    MetricsLogger,
    _metric_to_float,
    get_default_callbacks,
)
from espnet3.components.data import data_organizer as data_organizer_module
from espnet3.components.modeling.lightning_module import ESPnetLightningModule
from espnet3.components.trainers.trainer import ESPnet3LightningTrainer

# ===============================================================
# Test Case Summary for AverageCheckpointsCallback
# ===============================================================
#
# Normal Cases
# | Test Name                                      | Description                       |
# |-----------------------------------------------|------------------------------------|
# | test_average_checkpoints_callback_on_validation_end  | Verifies that checkpoint    |
# |                        | averaging and saving works correctly with dummy weights.  |
# | test_get_default_callbacks_structure          | Checks structure and types of      |
# |                                   | callbacks returned by get_default_callbacks(). |
# | test_average_checkpoints_with_multiple_metrics| Confirms correct averaging for     |
# |                |  multiple ModelCheckpoint instances with different monitor names. |
# | test_output_filename_format                 | Ensures output filename is formatted |
# |                                         | using monitor name and checkpoint count. |
# | test_duplicate_learning_rate_monitor_from_config | Confirms that if                |
# | |LearningRateMonitor is defined both by default and in the config, duplicates occur|
# | | (no deduplication or warning yet).                                       |
#
# Edge/Error Cases
# | Test Name                                      | Description                       |
# |-----------------------------------------------|------------------------------------|
# | test_average_checkpoint_on_non_global_zero    | Ensures callback is skipped when   |
# |                       | trainer.is_global_zero is False (e.g., non-main DDP rank). |
# | test_average_checkpoint_with_inconsistent_keys| Raises KeyError if state_dict keys |
# |                                               | differ across checkpoints. |
# | test_average_checkpoint_with_int_and_float_mix| Confirms floats are averaged,      |
# |          | num_batches_tracked is summed and other ints keep the first value.|


@pytest.fixture
def dummy_state_dict():
    return {
        "state_dict": {
            "model.layer.weight": torch.tensor([1.0, 2.0]),
            "model.layer.bias": torch.tensor([0.5]),
            "model.bn.num_batches_tracked": torch.tensor(100, dtype=torch.int64),
        }
    }


def _mock_pl_module(*keys):
    """Build a pl_module mock whose `state_dict()` exposes the given keys.

    `AverageCheckpointsCallback` uses `pl_module.state_dict().keys()` as the
    reference key set to decide whether a `model.` prefix must be stripped
    from the loaded checkpoints.
    """
    module = mock.Mock()
    module.state_dict.return_value = {key: None for key in keys}
    return module


def test_average_checkpoints_callback_on_validation_end(tmp_path, dummy_state_dict):
    """Test average checkpoints.

    Ensure AverageCheckpointsCallback correctly averages and saves model.
    """
    ckpt_paths = [tmp_path / f"ckpt_{i}.ckpt" for i in range(2)]

    with (
        mock.patch("torch.load", return_value=dummy_state_dict),
        mock.patch("torch.save") as mock_save,
    ):

        callback = AverageCheckpointsCallback(
            output_dir=str(tmp_path),
            best_ckpt_callbacks=[
                mock.Mock(
                    best_k_models={str(p): 0.0 for p in ckpt_paths},
                    monitor="valid/loss",
                )
            ],
        )
        trainer = mock.Mock()
        trainer.is_global_zero = True

        pl_module = _mock_pl_module(
            "layer.weight", "layer.bias", "bn.num_batches_tracked"
        )
        callback.on_validation_end(trainer, pl_module=pl_module)

        mock_save.assert_called_once()

        save_path = mock_save.call_args[0][1]
        assert Path(save_path).name.startswith("valid.loss.ave_2best.pth")

        averaged_state = mock_save.call_args[0][0]
        assert torch.allclose(averaged_state["layer.weight"], torch.tensor([1.0, 2.0]))
        assert torch.allclose(averaged_state["layer.bias"], torch.tensor([0.5]))
        assert "bn.num_batches_tracked" in averaged_state


def test_get_default_callbacks_structure():
    """Test Get default callbacks.

    Verify the structure and types of callbacks returned.
    """
    callbacks = get_default_callbacks(
        exp_dir="test_utils/espnet3_dummy/",
        best_model_criterion=[("valid/loss", 2, "min"), ("valid/wer", 2, "min")],
    )

    assert len(callbacks) == 8

    monitor_names = [None, "valid/loss", "valid/wer"]  # None for last checkpoint
    ckpt_callbacks = [cb for cb in callbacks if isinstance(cb, ModelCheckpoint)]
    for cb, expected_monitor in zip(ckpt_callbacks, monitor_names):
        assert cb.monitor == expected_monitor

    has_ave = any(isinstance(cb, AverageCheckpointsCallback) for cb in callbacks)
    assert has_ave
    assert any(isinstance(cb, BestCheckpointLink) for cb in callbacks)


def test_average_checkpoints_with_multiple_metrics(tmp_path, dummy_state_dict):
    """Test averaging for multiple ModelCheckpoints with different monitor names."""
    ckpt_paths_1 = [tmp_path / f"ckpt_loss_{i}.ckpt" for i in range(2)]
    ckpt_paths_2 = [tmp_path / f"ckpt_acc_{i}.ckpt" for i in range(2)]

    with (
        mock.patch("torch.load", return_value=dummy_state_dict),
        mock.patch("torch.save") as mock_save,
    ):
        callback = AverageCheckpointsCallback(
            output_dir=str(tmp_path),
            best_ckpt_callbacks=[
                mock.Mock(
                    best_k_models={str(p): 0.0 for p in ckpt_paths_1},
                    monitor="valid/loss",
                ),
                mock.Mock(
                    best_k_models={str(p): 0.0 for p in ckpt_paths_2},
                    monitor="valid/acc",
                ),
            ],
        )
        trainer = mock.Mock(is_global_zero=True)
        pl_module = _mock_pl_module(
            "layer.weight", "layer.bias", "bn.num_batches_tracked"
        )
        callback.on_validation_end(trainer, pl_module=pl_module)

        assert mock_save.call_count == 2
        filenames = [Path(call.args[1]).name for call in mock_save.call_args_list]
        assert "valid.loss.ave_2best.pth" in filenames
        assert "valid.acc.ave_2best.pth" in filenames


def test_output_filename_format(tmp_path, dummy_state_dict):
    """Ensure output filename is formatted properly."""
    ckpt_paths = [tmp_path / f"ckpt_{i}.ckpt" for i in range(3)]

    with (
        mock.patch("torch.load", return_value=dummy_state_dict),
        mock.patch("torch.save") as mock_save,
    ):
        callback = AverageCheckpointsCallback(
            output_dir=str(tmp_path),
            best_ckpt_callbacks=[
                mock.Mock(
                    best_k_models={str(p): 0.0 for p in ckpt_paths},
                    monitor="some/metric",
                )
            ],
        )
        trainer = mock.Mock(is_global_zero=True)
        pl_module = _mock_pl_module(
            "layer.weight", "layer.bias", "bn.num_batches_tracked"
        )
        callback.on_validation_end(trainer, pl_module=pl_module)

        filename = Path(mock_save.call_args[0][1]).name
        assert filename == "some.metric.ave_3best.pth"


def test_average_checkpoint_on_non_global_zero(tmp_path, dummy_state_dict):
    """Ensure averaging does nothing when not global rank 0."""
    with (
        mock.patch("torch.load", return_value=dummy_state_dict),
        mock.patch("torch.save") as mock_save,
    ):
        callback = AverageCheckpointsCallback(
            output_dir=str(tmp_path),
            best_ckpt_callbacks=[
                mock.Mock(best_k_models={"dummy.ckpt": 0.0}, monitor="valid/loss")
            ],
        )
        trainer = mock.Mock(is_global_zero=False)
        callback.on_validation_end(trainer, pl_module=mock.Mock())

        mock_save.assert_not_called()


def test_average_checkpoint_with_inconsistent_keys(tmp_path):
    """Raise error when checkpoints have inconsistent keys."""
    ckpt_path1 = tmp_path / "ckpt_1.ckpt"
    ckpt_path2 = tmp_path / "ckpt_2.ckpt"

    inconsistent_state_dicts = [
        {"state_dict": {"model.layer.weight": torch.tensor([1.0])}},  # 1 key
        {
            "state_dict": {
                "model.layer.weight": torch.tensor([1.0]),
                "model.layer.bias": torch.tensor([0.5]),
            }
        },
    ]

    def load_side_effect(path, *args, **kwargs):
        return inconsistent_state_dicts.pop(0)

    with (
        mock.patch("torch.load", side_effect=load_side_effect),
        pytest.raises(KeyError),
    ):
        callback = AverageCheckpointsCallback(
            output_dir=str(tmp_path),
            best_ckpt_callbacks=[
                mock.Mock(
                    best_k_models={str(ckpt_path1): 0.0, str(ckpt_path2): 0.0},
                    monitor="valid/loss",
                )
            ],
        )
        trainer = mock.Mock(is_global_zero=True)
        pl_module = _mock_pl_module("layer.weight")
        callback.on_validation_end(trainer, pl_module=pl_module)


def test_average_checkpoint_with_int_and_float_mix(tmp_path):
    """Average floats, sum num_batches_tracked, keep other ints from the first."""
    ckpt_path1 = tmp_path / "ckpt_1.ckpt"
    ckpt_path2 = tmp_path / "ckpt_2.ckpt"

    mock_state_dicts = [
        {
            "state_dict": {
                "model.weight": torch.tensor([2.0, 4.0]),
                "model.bn.num_batches_tracked": torch.tensor(10, dtype=torch.int64),
                "model.kernel.L": torch.tensor(228, dtype=torch.int64),
            }
        },
        {
            "state_dict": {
                "model.weight": torch.tensor([6.0, 2.0]),
                "model.bn.num_batches_tracked": torch.tensor(30, dtype=torch.int64),
                "model.kernel.L": torch.tensor(228, dtype=torch.int64),
            }
        },
    ]

    def load_side_effect(path, *args, **kwargs):
        return mock_state_dicts.pop(0)

    with (
        mock.patch("torch.load", side_effect=load_side_effect),
        mock.patch("torch.save") as mock_save,
    ):
        callback = AverageCheckpointsCallback(
            output_dir=str(tmp_path),
            best_ckpt_callbacks=[
                mock.Mock(
                    best_k_models={str(ckpt_path1): 0.0, str(ckpt_path2): 0.0},
                    monitor="valid/loss",
                )
            ],
        )
        trainer = mock.Mock(is_global_zero=True)
        pl_module = _mock_pl_module("weight", "bn.num_batches_tracked", "kernel.L")
        callback.on_validation_end(trainer, pl_module=pl_module)

        saved = mock_save.call_args[0][0]
        # Float averaged
        assert torch.allclose(saved["weight"], torch.tensor([4.0, 3.0]))
        assert saved["bn.num_batches_tracked"] == 40
        assert saved["kernel.L"] == 228


def test_average_checkpoint_without_model_prefix(tmp_path):
    """Average checkpoints whose keys have no `model.` prefix.

    Models built via an espnet2 Task (e.g. `ASRTask.build_model`) expose their
    own submodules (`frontend`, `encoder`, `decoder`, ...) directly, so
    `ESPnetLightningModule.state_dict()` returns keys without a `model.`
    prefix. Averaging must not silently drop these parameters.
    """
    ckpt_path1 = tmp_path / "ckpt_1.ckpt"
    ckpt_path2 = tmp_path / "ckpt_2.ckpt"

    mock_state_dicts = [
        {
            "state_dict": {
                "encoder.weight": torch.tensor([2.0, 4.0]),
                "decoder.bias": torch.tensor([1.0]),
            }
        },
        {
            "state_dict": {
                "encoder.weight": torch.tensor([6.0, 2.0]),
                "decoder.bias": torch.tensor([3.0]),
            }
        },
    ]

    def load_side_effect(path, *args, **kwargs):
        return mock_state_dicts.pop(0)

    with (
        mock.patch("torch.load", side_effect=load_side_effect),
        mock.patch("torch.save") as mock_save,
    ):
        callback = AverageCheckpointsCallback(
            output_dir=str(tmp_path),
            best_ckpt_callbacks=[
                mock.Mock(
                    best_k_models={str(ckpt_path1): 0.0, str(ckpt_path2): 0.0},
                    monitor="valid/loss",
                )
            ],
        )
        trainer = mock.Mock(is_global_zero=True)
        pl_module = _mock_pl_module("encoder.weight", "decoder.bias")
        callback.on_validation_end(trainer, pl_module=pl_module)

        saved = mock_save.call_args[0][0]
        assert torch.allclose(saved["encoder.weight"], torch.tensor([4.0, 3.0]))
        assert torch.allclose(saved["decoder.bias"], torch.tensor([2.0]))


def test_average_checkpoint_keys_mismatch_current_model(tmp_path, dummy_state_dict):
    """Raise a KeyError when checkpoint keys never match the live model.

    Neither the raw checkpoint keys nor the `model.`-stripped keys match
    `pl_module.state_dict()`, which signals a genuine mismatch (e.g. loading
    checkpoints saved for a different model architecture) rather than the
    ordinary `model.`-prefix ambiguity.
    """
    ckpt_paths = [tmp_path / f"ckpt_{i}.ckpt" for i in range(2)]

    with (
        mock.patch("torch.load", return_value=dummy_state_dict),
        mock.patch("torch.save"),
        pytest.raises(KeyError),
    ):
        callback = AverageCheckpointsCallback(
            output_dir=str(tmp_path),
            best_ckpt_callbacks=[
                mock.Mock(
                    best_k_models={str(p): 0.0 for p in ckpt_paths},
                    monitor="valid/loss",
                )
            ],
        )
        trainer = mock.Mock(is_global_zero=True)
        pl_module = _mock_pl_module("totally.unrelated.param")
        callback.on_validation_end(trainer, pl_module=pl_module)


def test_average_checkpoint_with_no_checkpoints(tmp_path):
    """Ensure averaging does nothing when there are no checkpoints."""
    with mock.patch("torch.save") as mock_save:
        callback = AverageCheckpointsCallback(
            output_dir=str(tmp_path),
            best_ckpt_callbacks=[mock.Mock(best_k_models={}, monitor="valid/loss")],
        )
        trainer = mock.Mock(is_global_zero=True)
        # This should not raise an exception
        callback.on_validation_end(trainer, pl_module=_mock_pl_module())

        mock_save.assert_not_called()


def test_duplicate_learning_rate_monitor_from_config():
    """Test duplicate LearningRateMonitor creation.

    Verify that when a LearningRateMonitor is provided both by default and in the user
    configuration, two separate instances are created. The current behavior does not
    emit a warning or perform any deduplication of these callbacks.
    """
    # First, get the default callbacks (contains exactly one LearningRateMonitor)
    callbacks = get_default_callbacks(
        exp_dir="test_utils/espnet3_dummy/",
        best_model_criterion=[("valid/loss", 2, "min")],
    )
    # Ensure only one LearningRateMonitor is included by default
    assert sum(isinstance(cb, LearningRateMonitor) for cb in callbacks) == 1

    # Simulate specifying LearningRateMonitor again via config (Hydra-style)
    cfg = OmegaConf.create(
        {"callbacks": [{"_target_": "lightning.pytorch.callbacks.LearningRateMonitor"}]}
    )
    # Append the instantiated callback to mimic trainer logic
    for cb_conf in cfg.callbacks:
        callbacks.append(instantiate(cb_conf))

    # Now we should have duplicates (2 LearningRateMonitor instances)
    # because no deduplication or warning is implemented yet
    assert sum(isinstance(cb, LearningRateMonitor) for cb in callbacks) == 2

    # AverageCheckpointsCallback should still be exactly one (unaffected by duplicates)
    assert sum(isinstance(cb, AverageCheckpointsCallback) for cb in callbacks) == 1


def test_metric_to_float_rejects_non_scalar_tensor():
    with pytest.raises(AssertionError, match="supports only scalar metric values"):
        _metric_to_float(torch.tensor([1.0, 2.0]))


def test_metric_to_float_rejects_unsupported_type():
    with pytest.raises(
        AssertionError, match="does not support metric values of type dict"
    ):
        _metric_to_float({"loss": 1.0})


@pytest.mark.parametrize("max_epochs", [1, 2])
def test_average_includes_final_checkpoint_after_fit(tmp_path, max_epochs):
    """Lightning runs ModelCheckpoint after ordinary validation callbacks."""
    import lightning as L
    from torch.utils.data import DataLoader, TensorDataset

    class TinyModel(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def training_step(self, batch, batch_idx):
            return self.weight.square()

        def validation_step(self, batch, batch_idx):
            self.log("valid/loss", self.weight.square())

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    checkpoint = ModelCheckpoint(
        dirpath=tmp_path,
        monitor="valid/loss",
        save_top_k=2,
        save_on_train_epoch_end=False,
    )
    average = AverageCheckpointsCallback(str(tmp_path), [checkpoint])
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=max_epochs,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[checkpoint, average],
    )
    data = DataLoader(TensorDataset(torch.ones(1)), batch_size=1)
    trainer.fit(TinyModel(), data, data)
    saved = torch.load(
        tmp_path / f"valid.loss.ave_{max_epochs}best.pth", weights_only=True
    )
    values = [
        torch.load(p, weights_only=True)["state_dict"]["weight"]
        for p in checkpoint.best_k_models
    ]
    assert len(values) == max_epochs
    assert torch.allclose(saved["weight"], torch.stack(values).mean(0))


@pytest.mark.parametrize("interrupt", [False, True])
def test_best_checkpoint_link_is_readable_before_training_ends(tmp_path, interrupt):
    """The best link is refreshed after each epoch, not only at training end."""
    import lightning as L
    from torch.utils.data import DataLoader, TensorDataset

    checkpoint = ModelCheckpoint(
        dirpath=tmp_path,
        monitor="valid/acc",
        mode="max",
        save_top_k=2,
        save_on_train_epoch_end=False,
    )
    seen = []

    class TinyModel(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def training_step(self, batch, batch_idx):
            return self.weight.square()

        def validation_step(self, batch, batch_idx):
            self.log("valid/acc", [0.1, 0.8, 0.2][self.current_epoch])

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

        def on_train_epoch_end(self):
            link = tmp_path / "valid.acc.best.pth"
            assert link.resolve() == Path(checkpoint.best_model_path).resolve()
            saved = torch.load(link, weights_only=True)
            assert saved["epoch"] == min(self.current_epoch, 1)
            seen.append(self.current_epoch)
            if interrupt:
                raise RuntimeError("Interrupted after the saved epoch")

    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=3,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[checkpoint, BestCheckpointLink(str(tmp_path), [checkpoint])],
    )
    data = DataLoader(TensorDataset(torch.ones(1)), batch_size=1)
    if interrupt:
        with pytest.raises(RuntimeError, match="Interrupted after"):
            trainer.fit(TinyModel(), data, data)
    else:
        trainer.fit(TinyModel(), data, data)
    assert seen == ([0] if interrupt else [0, 1, 2])
    assert (tmp_path / "valid.acc.best.pth").is_file()


def test_best_checkpoint_link_on_non_global_zero(tmp_path):
    """Only the global rank 0 process writes the links."""
    checkpoint = mock.Mock(monitor="valid/acc", best_model_path=str(tmp_path / "a"))
    trainer = mock.Mock(is_global_zero=False)
    BestCheckpointLink(str(tmp_path), [checkpoint]).on_train_end(trainer, None)
    assert not (tmp_path / "valid.acc.best.pth").exists()


# ---------------------------------------------------------------
# trainer-callbacks#07: end-to-end coverage with a real Lightning run
# ---------------------------------------------------------------


class _TinyRegressionDataset:
    """4 deterministic (x, y=2x) points; both x and y are model kwargs.

    Values are numpy arrays (not torch tensors) because the default
    collate_fn is CommonCollateFn, which inspects ``.dtype.kind`` -- a numpy
    attribute that a bare ``torch.Tensor`` does not have.
    """

    def __init__(self, path=None):
        self.data = [
            {
                "x": np.array([float(i)], dtype=np.float32),
                "y": np.array([2.0 * i], dtype=np.float32),
            }
            for i in range(1, 5)
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class _TinyRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x, y, **kwargs):
        pred = self.linear(x)
        loss = torch.nn.functional.mse_loss(pred, y)
        return loss, {"loss": loss.detach()}, None


@pytest.fixture
def _patch_tiny_dataset(monkeypatch):
    monkeypatch.setattr(
        data_organizer_module,
        "instantiate_dataset_reference",
        lambda config, recipe_dir=None: _TinyRegressionDataset(),
    )


@pytest.mark.execution_timeout(60)
def test_default_callbacks_e2e_produces_real_best_and_averaged_checkpoints(
    tmp_path, _patch_tiny_dataset
):
    """Drive 3 real training epochs through get_default_callbacks() and CSVLogger.

    Regression coverage for trainer-callbacks#07: every existing test in this
    file replaces ModelCheckpoint with mocks and calls
    AverageCheckpointsCallback.on_validation_end() directly with
    torch.load/save mocked out, so a real Lightning run was never exercised.
    This test trains a tiny real model for 3 epochs and asserts:
    (1) the top-2 best checkpoints and the averaged ``.pth`` both exist,
    (2) the averaged weights equal the real mean of the final top-2
        checkpoints (no mocking), and
    (3) get_default_callbacks()'s returned list matches its documented order
        contract.

    Lightning's CallbackConnector moves every ``ModelCheckpoint`` to the
    *end* of the runtime callback list regardless of the order passed to
    ``Trainer(callbacks=...)``, so ``AverageCheckpointsCallback.on_validation_end``
    runs with the *previous* epoch's ``best_k_models``. The callback therefore
    averages once more in ``on_train_end``, after the last checkpoint is saved,
    which assertion (2) checks. Assertion (3) checks the *construction-time*
    order contract from ``get_default_callbacks()`` itself, not runtime
    ``trainer.callbacks`` order, since the latter is reshuffled by Lightning,
    not by ESPnet3.

    EMA-enabled verification is out of scope here (not wired into
    get_default_callbacks by default); see the finding's outlook.
    """
    exp_dir = tmp_path / "exp"
    model_config = OmegaConf.create(
        {
            "exp_dir": str(exp_dir),
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.1},
            "scheduler": {
                "_target_": "torch.optim.lr_scheduler.StepLR",
                "step_size": 10,
            },
            "dataset": {
                "_target_": "espnet3.components.data.data_organizer.DataOrganizer",
                "train": [{"name": "train_dummy", "data_src": "dummy/regression"}],
                "valid": [{"name": "valid_dummy", "data_src": "dummy/regression"}],
            },
            "dataloader": {
                "train": {"batch_size": 4, "shuffle": False, "iter_factory": None},
                "valid": {"batch_size": 4, "shuffle": False, "iter_factory": None},
            },
            "num_device": 1,
        }
    )
    module = ESPnetLightningModule(_TinyRegressionModel(), model_config)

    trainer_config = OmegaConf.create(
        {
            "accelerator": "cpu",
            "devices": 1,
            "num_nodes": 1,
            "max_epochs": 3,
            "num_sanity_val_steps": 0,
            "log_every_n_steps": 1,
            "logger": {
                "_target_": "lightning.pytorch.loggers.CSVLogger",
                "save_dir": str(tmp_path / "csv"),
                "name": "e2e",
            },
        }
    )
    wrapper = ESPnet3LightningTrainer(
        model=module,
        exp_dir=str(exp_dir),
        config=trainer_config,
        best_model_criterion=OmegaConf.create([["valid/loss", 2, "min"]]),
    )

    wrapper.fit()

    callbacks = wrapper.trainer.callbacks
    ckpt_callbacks = [cb for cb in callbacks if isinstance(cb, ModelCheckpoint)]
    best_ckpt_callback = next(cb for cb in ckpt_callbacks if cb.monitor == "valid/loss")

    # (1) files exist
    assert len(best_ckpt_callback.best_k_models) == 2
    for ckpt_path in best_ckpt_callback.best_k_models:
        assert Path(ckpt_path).is_file()
    ave_path = exp_dir / "valid.loss.ave_2best.pth"
    assert ave_path.is_file()
    best_link = exp_dir / "valid.loss.best.pth"
    assert best_link.resolve() == Path(best_ckpt_callback.best_model_path).resolve()

    # (2) the averaged weights are the real mean of the final top-2
    # checkpoints, including the last epoch's (see docstring).
    real_states = [
        torch.load(p, map_location="cpu", weights_only=False)["state_dict"]
        for p in best_ckpt_callback.best_k_models
    ]
    assert len(real_states) == 2
    # ESPnetLightningModule.state_dict() delegates directly to the wrapped
    # model's own state_dict(), so checkpoint keys are unprefixed ("linear.*",
    # not "model.linear.*").
    expected_weight = sum(s["linear.weight"] for s in real_states) / len(real_states)
    expected_bias = sum(s["linear.bias"] for s in real_states) / len(real_states)
    averaged = torch.load(ave_path, map_location="cpu", weights_only=False)
    assert torch.allclose(averaged["linear.weight"], expected_weight)
    assert torch.allclose(averaged["linear.bias"], expected_bias)

    # (3) get_default_callbacks()'s own returned list follows its documented
    # order contract (last-ckpt, best-ckpt(s), average, best link, LR monitor,
    # MetricsLogger, progress bar). This is the ESPnet3-owned contract;
    # Lightning's runtime reordering of ModelCheckpoint (see docstring above)
    # is Lightning's behavior, not ESPnet3's, so it is not asserted here.
    constructed = get_default_callbacks(
        exp_dir=str(exp_dir), best_model_criterion=[("valid/loss", 2, "min")]
    )
    kinds = [type(cb) for cb in constructed]
    assert kinds.index(ModelCheckpoint) < kinds.index(AverageCheckpointsCallback)
    assert kinds.index(AverageCheckpointsCallback) < kinds.index(BestCheckpointLink)
    assert kinds.index(BestCheckpointLink) < kinds.index(LearningRateMonitor)
    assert kinds.index(LearningRateMonitor) < kinds.index(MetricsLogger)
    assert kinds.index(MetricsLogger) < kinds.index(TQDMProgressBar)
