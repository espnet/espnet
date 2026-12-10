"""Tests for espnet3/systems/esp2_s2t/system.py."""

import pytest
from omegaconf import OmegaConf

pytest.importorskip("lightning")

import espnet3.systems.esp2_s2t.system as sysmod  # noqa: E402
from espnet3.systems.esp2_s2t.system import ESP2S2TSystem  # noqa: E402


def test_pack_model_uses_publication_role():
    pack = next(stage for stage in ESP2S2TSystem.stages if stage.name == "pack_model")
    assert pack.config == "publication"


class _RecordingTrainer:
    def __init__(self):
        self.collect_stats_calls = 0

    def collect_stats(self):
        self.collect_stats_calls += 1


def _collect_stats_system(tmp_path, monkeypatch):
    """Build a system whose collect_stats records the config it would train on."""
    config = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "model": {"normalize": None, "normalize_conf": None},
        }
    )
    system = ESP2S2TSystem(training_config=config)
    trainer = _RecordingTrainer()
    seen = []

    def fake_build_trainer(cfg):
        seen.append(cfg)
        return trainer

    monkeypatch.setattr(sysmod, "_build_trainer", fake_build_trainer)
    monkeypatch.setattr(sysmod, "_ensure_directories", lambda cfg: None)
    return system, trainer, seen


def test_collect_stats_delegates_to_the_trainer(tmp_path, monkeypatch):
    system, trainer, seen = _collect_stats_system(tmp_path, monkeypatch)
    system.collect_stats()

    assert trainer.collect_stats_calls == 1
    assert seen == [system.stage_configs["collect_stats"]]


def test_collect_stats_preserves_a_null_normalize(tmp_path, monkeypatch):
    """collect_stats passes `model.normalize: null` to the task builder unchanged.

    espnet2.tasks.s2t declares normalize with the default "utterance_mvn". If the
    key were dropped, that default would be used, and the model would get a
    normalizer. A recipe that fine-tunes Whisper disables normalization, because
    the encoder already expects its own log-mel scaling. An added normalizer would
    change the input distribution without any error.
    """
    system, _, seen = _collect_stats_system(tmp_path, monkeypatch)
    system.collect_stats()

    model_cfg = seen[0].model
    assert "normalize" in model_cfg
    assert model_cfg.normalize is None
    assert "normalize_conf" in model_cfg
    assert model_cfg.normalize_conf is None


def test_collect_stats_resolves_a_sibling_interpolation_into_model(
    tmp_path, monkeypatch
):
    """A top-level key interpolated from inside ``model:`` must resolve.

    ``self.training_config`` is the role's own config as given, not yet
    resolved or merged with the stage's own_keys snapshot. Extracting
    ``config.model`` out of it on its own (as ``_instantiate_model`` does)
    then fails to resolve a reference to a sibling top-level key, such as
    ``mini_an4/esp2_s2t``'s ``token_list_path: ...`` /
    ``model.token_list: ${token_list_path}``. ``collect_stats`` must instead
    pass the already-resolved ``self.stage_configs["collect_stats"]``.
    """
    config = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "token_list_path": str(tmp_path / "tokens.txt"),
            "model": {
                "normalize": None,
                "normalize_conf": None,
                "token_list": "${token_list_path}",
            },
        }
    )
    system = ESP2S2TSystem(training_config=config)
    trainer = _RecordingTrainer()
    seen = []

    def fake_build_trainer(cfg):
        # Mirrors _instantiate_model's OmegaConf.create(config.model): that
        # detaches the subtree from its parent, so a sibling interpolation
        # only resolves here if `cfg` itself was already fully resolved.
        model_config = OmegaConf.create(cfg.model)
        seen.append(OmegaConf.to_container(model_config, resolve=True))
        return trainer

    monkeypatch.setattr(sysmod, "_build_trainer", fake_build_trainer)
    monkeypatch.setattr(sysmod, "_ensure_directories", lambda cfg: None)

    system.collect_stats()

    assert seen[0]["token_list"] == str(tmp_path / "tokens.txt")
