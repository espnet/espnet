"""Tests for the ESPnet3 enhancement system."""

from omegaconf import OmegaConf

from espnet3.systems.base.system import BaseSystem
from espnet3.systems.esp2_enh import ESP2EnhSystem
from espnet3.systems.launch import launch


def test_enhancement_system_keeps_stage_configs(tmp_path):
    train_cfg = OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
    infer_cfg = OmegaConf.create({"inference_dir": str(tmp_path / "infer")})
    metrics_cfg = OmegaConf.create({"metrics": []})

    system = ESP2EnhSystem(
        training_config=train_cfg,
        inference_config=infer_cfg,
        metrics_config=metrics_cfg,
    )

    assert isinstance(system, BaseSystem)
    assert system.training_config is train_cfg
    assert system.inference_config is infer_cfg
    assert system.metrics_config is metrics_cfg


def test_launch_resolves_inference_config_before_preparation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    training = tmp_path / "training.yaml"
    training.write_text(f"exp_dir: {tmp_path / 'exp'}\n", encoding="utf-8")
    inference = tmp_path / "inference.yaml"
    inference.write_text("{}\n", encoding="utf-8")
    observed_dirs = []

    def record_inference_dir(system):
        observed_dirs.append(system.inference_config.inference_dir)

    monkeypatch.setattr(ESP2EnhSystem, "create_dataset", record_inference_dir)
    monkeypatch.setattr(ESP2EnhSystem, "infer", record_inference_dir)
    launch(
        ESP2EnhSystem,
        argv=[
            "--stages",
            "create_dataset",
            "infer",
            "--training_config",
            str(training),
            "--inference_config",
            str(inference),
        ],
    )

    assert observed_dirs == [str(tmp_path / "exp" / "inference")] * 2
