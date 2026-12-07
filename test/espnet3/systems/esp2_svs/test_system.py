"""Tests for the ESPnet3 SVS system stages."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

import espnet3.systems.esp2_svs.system as sysmod
from espnet3.contract.stages import roles, stage_names
from espnet3.systems.esp2_svs.system import ESP2SVSSystem

TEMPLATE_CONF = Path(__file__).resolve().parents[4] / "egs3/TEMPLATE/esp2_svs/conf"


def _training_config(tmp_path, **extra):
    return OmegaConf.create(
        {
            "task": "espnet3.systems.esp2_svs.task.GANSVSTask",
            "exp_dir": str(tmp_path / "exp"),
            "stats_dir": str(tmp_path / "exp" / "stats"),
            "model": {
                "svs": "vits",
                "normalize": "global_mvn",
                "normalize_conf": {"stats_file": "missing.npz"},
            },
            **extra,
        }
    )


class FakeTrainer:
    def __init__(self):
        self.calls = []

    def collect_stats(self):
        self.calls.append(("collect_stats",))

    def fit(self, **kwargs):
        self.calls.append(("fit", kwargs))


@pytest.fixture
def fake_gan(monkeypatch):
    """Replace the model builder and the GAN trainer, recording their inputs."""
    seen = {"trainer": FakeTrainer()}

    def fake_get_espnet_model(task, model_config):
        seen["task"] = task
        seen["model_config"] = model_config
        return "model"

    def fake_build_gan_trainer(config, model):
        seen["model"] = model
        return seen["trainer"]

    def fake_save_espnet_config(task, config, output_dir):
        seen["saved"] = (task, output_dir)

    monkeypatch.setattr(sysmod, "get_espnet_model", fake_get_espnet_model)
    monkeypatch.setattr(sysmod, "build_gan_trainer", fake_build_gan_trainer)
    monkeypatch.setattr(sysmod, "save_espnet_config", fake_save_espnet_config)
    return seen


def test_stages_add_the_data_stages_and_leave_out_the_demo():
    assert stage_names(ESP2SVSSystem) == [
        "create_dataset",
        "remove_long_short",
        "create_token_list",
        "collect_stats",
        "train",
        "infer",
        "measure",
        "pack_model",
        "upload_model",
    ]


def test_every_role_has_a_template_config():
    for role in roles(ESP2SVSSystem):
        assert (TEMPLATE_CONF / f"{role}.yaml").is_file(), role


@pytest.mark.parametrize("stage", ["remove_long_short", "create_token_list"])
def test_data_stages_run_the_f5tts_functions(tmp_path, monkeypatch, stage):
    seen = []
    monkeypatch.setattr(sysmod, stage, seen.append)
    system = ESP2SVSSystem(training_config=_training_config(tmp_path))
    getattr(system, stage)()
    assert seen == [system.training_config]
    with pytest.raises(TypeError, match="does not accept arguments"):
        getattr(system, stage)("unexpected")


def test_collect_stats_drops_normalize_and_uses_the_gan_trainer(tmp_path, fake_gan):
    ESP2SVSSystem(training_config=_training_config(tmp_path)).collect_stats()
    assert fake_gan["task"] == "espnet3.systems.esp2_svs.task.GANSVSTask"
    assert fake_gan["model_config"] == {"svs": "vits"}
    assert fake_gan["model"] == "model"
    assert fake_gan["trainer"].calls == [("collect_stats",)]
    assert (tmp_path / "exp" / "stats").is_dir()


def test_train_saves_the_espnet_config_and_fits(tmp_path, fake_gan):
    config = _training_config(tmp_path, fit={"ckpt_path": "last"})
    ESP2SVSSystem(training_config=config).train()
    assert fake_gan["model_config"]["normalize"] == "global_mvn"
    assert fake_gan["saved"] == (config.task, config.exp_dir)
    assert fake_gan["trainer"].calls == [("fit", {"ckpt_path": "last"})]


def test_train_rejects_stage_args(tmp_path):
    system = ESP2SVSSystem(training_config=_training_config(tmp_path))
    with pytest.raises(TypeError, match="does not accept arguments"):
        system.train("unexpected")


def test_train_needs_a_task(tmp_path, fake_gan):
    config = _training_config(tmp_path)
    config.task = None
    with pytest.raises(RuntimeError, match="training_config.task"):
        ESP2SVSSystem(training_config=config).train()
