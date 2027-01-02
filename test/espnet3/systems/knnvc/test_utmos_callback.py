"""Tests for the validation-time UTMOS callback."""

from types import SimpleNamespace

import pytest
import torch
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

from espnet3.systems.knnvc.src import utmos_callback
from espnet3.systems.knnvc.src.utmos_callback import UTMOSValidationCallback

HOP = 4


class _FakeVersaMetric:
    """Stands in for ``VersaMetric``: records the rows, returns a fixed UTMOS."""

    instances = []

    def __init__(self, score_config, outputs, use_gpu):
        self.outputs = outputs
        self.rows = []
        _FakeVersaMetric.instances.append(self)

    def update(self, wav, ref):
        self.rows = list(zip(wav, ref))

    def compute(self):
        return {self.outputs[0]: 3.5}


class _Pairs(Dataset):
    def __init__(self, n=3, frames=5):
        self.n, self.frames = n, frames

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        feats = torch.randn(self.frames, 2)
        speech = torch.randn(self.frames * HOP)
        return {"feats": feats, "speech": speech}


def _collate(items):
    # Same shape as the ESPnet3 batch: (ids, model kwargs).
    return (
        ["utt"],
        {
            "feats": torch.stack([i["feats"] for i in items]),
            "speech": torch.stack([i["speech"] for i in items]),
        },
    )


class _Generator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(2, HOP)

    def forward(self, feats):
        return self.proj(feats).flatten(1).unsqueeze(1)  # (B, 1, frames * HOP)


class _Module(LightningModule):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(generator=_Generator())
        self.generator = self.model.generator

    def training_step(self, batch, batch_idx):
        return self.generator(batch[1]["feats"]).sum()

    def validation_step(self, batch, batch_idx):
        self.generator(batch[1]["feats"])

    def configure_optimizers(self):
        return torch.optim.SGD(self.generator.parameters(), lr=0.1)


@pytest.fixture(autouse=True)
def fake_versa(monkeypatch):
    _FakeVersaMetric.instances = []
    monkeypatch.setattr(utmos_callback, "VersaMetric", _FakeVersaMetric)
    monkeypatch.setattr(utmos_callback, "_versa_installed", lambda: True)


def test_fit_start_requires_versa(monkeypatch):
    monkeypatch.setattr(utmos_callback, "_versa_installed", lambda: False)
    with pytest.raises(ImportError, match="install_versa.sh"):
        UTMOSValidationCallback().on_fit_start(SimpleNamespace(world_size=1), None)


def test_fit_start_rejects_several_processes():
    with pytest.raises(NotImplementedError):
        UTMOSValidationCallback().on_fit_start(SimpleNamespace(world_size=2), None)


def test_utmos_is_logged_in_time_for_the_checkpoint_monitor(tmp_path):
    checkpoint = ModelCheckpoint(
        dirpath=tmp_path, monitor="valid/utmos", mode="max", save_top_k=1
    )
    trainer = Trainer(
        max_epochs=2,
        check_val_every_n_epoch=2,
        callbacks=[UTMOSValidationCallback(), checkpoint],
        default_root_dir=tmp_path,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
    )
    loader = DataLoader(_Pairs(), batch_size=1, collate_fn=_collate)
    trainer.fit(_Module(), loader, loader)

    # Scored once: the sanity check and the epoch-1 skip do not count.
    assert len(_FakeVersaMetric.instances) == 1
    assert len(_FakeVersaMetric.instances[0].rows) == 3
    assert trainer.callback_metrics["valid/utmos"].item() == pytest.approx(3.5)
    assert checkpoint.best_model_path


def test_batches_of_several_utterances_are_refused(tmp_path):
    callback = UTMOSValidationCallback(work_dir=str(tmp_path))
    module = _Module()
    trainer = SimpleNamespace(sanity_checking=False)
    callback.on_validation_epoch_start(trainer, module)
    batch = _collate([_Pairs()[0], _Pairs()[0]])
    module.generator(batch[1]["feats"])
    with pytest.raises(ValueError, match="batch_size: 1"):
        callback.on_validation_batch_end(trainer, module, None, batch, 0)
    callback._hook.remove()


def test_waveforms_are_removed_after_scoring(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        utmos_callback.tempfile,
        "mkdtemp",
        lambda prefix: seen.append(str(tmp_path / "epoch")) or seen[-1],
    )
    (tmp_path / "epoch").mkdir()
    trainer = Trainer(
        max_epochs=1,
        callbacks=[UTMOSValidationCallback()],
        default_root_dir=tmp_path,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
        num_sanity_val_steps=0,
    )
    loader = DataLoader(_Pairs(), batch_size=1, collate_fn=_collate)
    trainer.fit(_Module(), loader, loader)
    assert seen and not (tmp_path / "epoch").exists()
