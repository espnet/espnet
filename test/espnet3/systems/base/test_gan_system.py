"""Tests for espnet3.systems.base.gan_system (BaseGANSystem)."""

import pytest
from omegaconf import OmegaConf

import espnet3.systems.base.gan_system as sysmod
from espnet2.train.abs_gan_espnet_model import AbsGANESPnetModel
from espnet3.systems.base.gan_system import BaseGANSystem
from espnet3.systems.base.system import BaseSystem

# ===============================================================
# Test Case Summary
# ===============================================================
#
# _build_trainer dispatch
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_build_trainer_dispatches_gan_models    | AbsGANESPnetModel goes to    |
# |                                             | _build_gan_trainer.          |
# | test_build_trainer_uses_plain_trainer       | Non-GAN models get the plain |
# |                                             | ESPnet3LightningTrainer.     |
# | test_plain_trainer_gets_top_level_init      | A top-level init reaches the |
# |                                             | plain trainer's config.      |
# | test_build_trainer_instantiates_model_once  | The model is built exactly   |
# |                          | once, so the global RNG is not advanced twice.   |
# | test_gan_trainer_hook_must_be_implemented   | The base class names the     |
# |                                             | missing hook.                |
#
# train / collect_stats stages
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_keeps_the_base_stage_list              | No stage is added or dropped.|
# | test_train_builds_trainer_and_fits          | train() forwards the fit     |
# |                                             | kwargs to trainer.fit().     |
# | test_train_without_fit_section              | A missing/empty fit section  |
# |                                             | calls fit() with no kwargs.  |
# | test_train_saves_espnet_config_for_task     | save_espnet_config runs only |
# |                                             | when training_config.task is set. |
# | test_train_rejects_stage_args               | Stage arguments raise        |
# |                                             | TypeError.                   |
# | test_collect_stats_uses_gan_aware_trainer   | collect_stats() builds the   |
# |                          | trainer through the system's _build_trainer.     |
# | test_collect_stats_keeps_normalize_in_model | The normalize keys reach the |
# |                                             | trainer config untouched.    |
# | test_prepare_training_runtime               | Directories, parallel, seed  |
# |                                             | and matmul precision are set.|


class _FakeGANModel(AbsGANESPnetModel):
    def forward(self, forward_generator: bool = True, **batch):
        raise NotImplementedError

    def collect_feats(self, **batch):
        raise NotImplementedError


class _GANSystem(BaseGANSystem):
    """A concrete system whose GAN trainer records what it was built from."""

    def _build_gan_trainer(self, model):
        return ("gan-trainer", self.training_config, model)


def _trainer_config(tmp_path):
    return OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "best_model_criterion": [["valid/loss", 3, "min"]],
            "trainer": {"accelerator": "cpu"},
            "model": {"_target_": "dummy.Model"},
        }
    )


# ---------------------------------------------------------------
# _build_trainer dispatch
# ---------------------------------------------------------------


def test_build_trainer_dispatches_gan_models(tmp_path, monkeypatch):
    """A GAN model is handed to the system's GAN trainer hook."""
    config = _trainer_config(tmp_path)
    model = _FakeGANModel()
    monkeypatch.setattr(sysmod, "_instantiate_model", lambda cfg: model)
    monkeypatch.setattr(
        sysmod,
        "ESPnet3LightningTrainer",
        lambda **kwargs: pytest.fail("plain trainer must not be used for GAN models"),
    )

    trainer = _GANSystem(training_config=config)._build_trainer()

    assert trainer == ("gan-trainer", config, model)


def test_build_trainer_uses_plain_trainer(tmp_path, monkeypatch):
    """A plain model gets the plain Lightning module and trainer."""
    config = _trainer_config(tmp_path)
    model = object()
    monkeypatch.setattr(sysmod, "_instantiate_model", lambda cfg: model)
    monkeypatch.setattr(sysmod, "ESPnetLightningModule", lambda m, cfg: ("lit", m, cfg))

    seen = []
    monkeypatch.setattr(
        sysmod,
        "ESPnet3LightningTrainer",
        lambda **kwargs: seen.append(kwargs) or "plain-trainer",
    )

    assert _GANSystem(training_config=config)._build_trainer() == "plain-trainer"
    assert seen == [
        {
            "model": ("lit", model, config),
            "exp_dir": config.exp_dir,
            "config": config.trainer,
            "best_model_criterion": config.best_model_criterion,
        }
    ]


def test_plain_trainer_gets_top_level_init(tmp_path, monkeypatch):
    """A top-level ``init`` is folded into the trainer config, as in the base."""
    config = _trainer_config(tmp_path)
    config.init = "xavier_uniform"
    monkeypatch.setattr(sysmod, "_instantiate_model", lambda cfg: object())
    monkeypatch.setattr(sysmod, "ESPnetLightningModule", lambda m, cfg: "lit")

    seen = []
    monkeypatch.setattr(
        sysmod,
        "ESPnet3LightningTrainer",
        lambda **kwargs: seen.append(kwargs["config"]) or "plain-trainer",
    )

    _GANSystem(training_config=config)._build_trainer()

    assert seen[0].init == "xavier_uniform"
    assert "init" not in config.trainer


def test_build_trainer_instantiates_model_once(tmp_path, monkeypatch):
    """Instantiating a model twice would advance the RNG and change training.

    The GAN dispatch is deliberately not implemented by delegating to the base
    builder, precisely so the model is created exactly once.
    """
    config = _trainer_config(tmp_path)
    calls = []

    def fake_instantiate(cfg):
        calls.append(cfg)
        return _FakeGANModel()

    monkeypatch.setattr(sysmod, "_instantiate_model", fake_instantiate)

    _GANSystem(training_config=config)._build_trainer()

    assert calls == [config]


def test_gan_trainer_hook_must_be_implemented(tmp_path, monkeypatch):
    """A system that does not supply the GAN trainer fails with its own name."""

    class _NoHookSystem(BaseGANSystem):
        pass

    monkeypatch.setattr(sysmod, "_instantiate_model", lambda cfg: _FakeGANModel())
    system = _NoHookSystem(training_config=_trainer_config(tmp_path))

    with pytest.raises(NotImplementedError, match="_NoHookSystem must implement"):
        system._build_trainer()


# ---------------------------------------------------------------
# train / collect_stats stages
# ---------------------------------------------------------------


def test_keeps_the_base_stage_list():
    """The class changes how two stages run, not which stages exist."""
    assert BaseGANSystem.stages == BaseSystem.stages


class _RecordingTrainer:
    def __init__(self):
        self.fit_calls = []
        self.collect_stats_calls = 0

    def fit(self, **kwargs):
        self.fit_calls.append(kwargs)

    def collect_stats(self):
        self.collect_stats_calls += 1


def _train_system(tmp_path, monkeypatch, extra=None):
    config = _trainer_config(tmp_path)
    config.seed = 0
    if extra:
        config.merge_with(OmegaConf.create(extra))

    system = _GANSystem(training_config=config)
    trainer = _RecordingTrainer()
    seen_configs = []

    def fake_build_trainer(self):
        seen_configs.append(self.training_config)
        return trainer

    monkeypatch.setattr(_GANSystem, "_build_trainer", fake_build_trainer)
    monkeypatch.setattr(
        _GANSystem, "_prepare_training_runtime", lambda self: None, raising=True
    )
    return system, trainer, seen_configs


def test_train_builds_trainer_and_fits(tmp_path, monkeypatch):
    """The train stage builds the trainer once and forwards the ``fit`` section."""
    system, trainer, seen_configs = _train_system(
        tmp_path, monkeypatch, extra={"fit": {"ckpt_path": "last"}}
    )

    system.train()

    assert seen_configs == [system.training_config]
    assert trainer.fit_calls == [{"ckpt_path": "last"}]


def test_train_without_fit_section(tmp_path, monkeypatch):
    """A missing or empty ``fit`` section means ``fit()`` with no arguments."""
    system, trainer, _ = _train_system(tmp_path, monkeypatch)
    system.train()
    assert trainer.fit_calls == [{}]

    system, trainer, _ = _train_system(tmp_path, monkeypatch, extra={"fit": {}})
    system.train()
    assert trainer.fit_calls == [{}]


def test_train_saves_espnet_config_for_task(tmp_path, monkeypatch):
    """The train stage writes the espnet2-style config when ``task`` is set."""
    saved = []
    monkeypatch.setattr(
        sysmod,
        "save_espnet_config",
        lambda task, cfg, exp_dir: saved.append((task, exp_dir)),
    )

    system, _, _ = _train_system(tmp_path, monkeypatch)
    system.train()
    assert saved == []

    system, _, _ = _train_system(tmp_path, monkeypatch, extra={"task": "tts"})
    system.train()
    assert saved == [("tts", system.training_config.exp_dir)]


def test_train_rejects_stage_args(tmp_path, monkeypatch):
    """Stages take no positional or keyword arguments."""
    system, _, _ = _train_system(tmp_path, monkeypatch)

    with pytest.raises(TypeError):
        system.train("unexpected")
    with pytest.raises(TypeError):
        system.train(unexpected=True)


def test_collect_stats_uses_gan_aware_trainer(tmp_path, monkeypatch):
    """The stats stage must not fall back to the base (non-GAN) builder."""
    system, trainer, seen_configs = _train_system(tmp_path, monkeypatch)

    system.collect_stats()

    assert seen_configs == [system.training_config]
    assert trainer.collect_stats_calls == 1
    with pytest.raises(TypeError):
        system.collect_stats("unexpected")


def test_collect_stats_keeps_normalize_in_model(tmp_path, monkeypatch):
    """`normalize: null` must reach the task builder; popping it restores GlobalMVN."""
    system, _, seen_configs = _train_system(
        tmp_path,
        monkeypatch,
        extra={"model": {"normalize": None, "normalize_conf": {}}},
    )

    system.collect_stats()

    model_config = seen_configs[0].model
    assert "normalize" in model_config and model_config.normalize is None
    assert "normalize_conf" in model_config


def test_prepare_training_runtime(tmp_path, monkeypatch):
    """The runtime setup seeds, sets parallelism and creates the directories."""
    config = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "stats_dir": str(tmp_path / "stats"),
            "seed": 777,
            "parallel": {"env": "local"},
        }
    )
    calls = {}
    monkeypatch.setattr(
        sysmod, "set_parallel", lambda arg: calls.setdefault("parallel", arg)
    )
    monkeypatch.setattr(
        sysmod.L,
        "seed_everything",
        lambda seed, workers=True: calls.setdefault("seed", seed),
    )
    monkeypatch.setattr(
        sysmod.torch,
        "set_float32_matmul_precision",
        lambda p: calls.setdefault("precision", p),
    )

    _GANSystem(training_config=config)._prepare_training_runtime()

    assert (tmp_path / "exp").is_dir() and (tmp_path / "stats").is_dir()
    assert calls == {"parallel": config.parallel, "seed": 777, "precision": "high"}

    # No parallel / seed configured, stats_dir left null: only the exp dir.
    calls.clear()
    bare = OmegaConf.create({"exp_dir": str(tmp_path / "exp2"), "stats_dir": None})
    _GANSystem(training_config=bare)._prepare_training_runtime()
    assert (tmp_path / "exp2").is_dir()
    assert calls == {"precision": "high"}
