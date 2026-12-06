"""Unit tests for espnet3.systems.lace.system."""

import shutil

import pytest
import torch.nn as nn
import yaml
from omegaconf import OmegaConf

import espnet3.systems.lace.system as sysmod
from espnet3.systems.lace.src.models.lace import LACE
from espnet3.systems.lace.system import (
    MODEL_CONFIG_NAME,
    LACESystem,
    build_lace_model_config,
    write_lace_model_config,
)
from test.espnet3.systems.lace._codec_dummies import (
    TASK,
    build_tiny_codec_conf,
    write_tiny_bundle,
)
from test.espnet3.systems.lace._gan_dummies import (
    DummyGANModel,
    build_gan_training_config,
)

COMPRESSION = {"name": "cosine_similarity", "params": {}, "eval_rate": 0.5}


def _build_training_config(tmp_path, **overrides):
    """Build a resolved LACE training config fine-tuning a bundle under tmp_path."""
    config = {
        "exp_dir": str(tmp_path / "exp"),
        "bundle_dir": str(tmp_path / "bundle"),
        "model": {
            "_target_": "espnet3.systems.lace.src.models.lace.LACE",
            "_convert_": "all",
            "pretrained_model_dir": "${bundle_dir}",
            "freeze_codec_module_name": "encoder",
            "compression_model": COMPRESSION,
        },
    }
    config.update(overrides)
    return OmegaConf.create(config)


class _DummyTrainer:
    """Records whether ``collect_stats`` and ``fit`` were called, and with what."""

    def __init__(self):
        """Start with nothing called."""
        self.collect_stats_called = False
        self.fit_called = False
        self.fit_kwargs = None

    def collect_stats(self):
        """Record the call."""
        self.collect_stats_called = True

    def fit(self, **kwargs):
        """Record the call and its kwargs."""
        self.fit_called = True
        self.fit_kwargs = kwargs


def _patch_runtime(monkeypatch, trainer):
    """Stub the trainer build and the process-level runtime hooks."""
    calls = {}
    monkeypatch.setattr(LACESystem, "_build_trainer", lambda self: trainer)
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
    return calls


# ---------------- build_lace_model_config / write_lace_model_config ----------------


def test_build_lace_model_config_strips_target_and_weight_source(tmp_path):
    """Hydra keys are dropped and interpolations resolved."""
    config = _build_training_config(tmp_path)

    spec = build_lace_model_config(config.model)

    assert spec == {
        "pretrained_model_dir": str(tmp_path / "bundle"),
        "freeze_codec_module_name": "encoder",
        "compression_model": COMPRESSION,
    }


def test_build_lace_model_config_accepts_plain_dict_and_drops_hydra_keys():
    """`_convert_: all` is added to every target node by the recipe config loader."""
    spec = build_lace_model_config(
        {"_target_": "x", "_convert_": "all", "_partial_": False, "codec": "encodec"}
    )
    assert spec == {"codec": "encodec"}


def test_build_lace_model_config_drops_freeze_param():
    """``freeze_param`` is the Lightning wrapper's key, not a ``LACE`` argument."""
    spec = build_lace_model_config(
        {
            "_target_": "espnet3.systems.lace.src.models.lace.LACE",
            "freeze_param": ["codec.generator.encoder"],
            "pretrained_model_tag": "espnet/libritts_encodec_24k",
        }
    )
    assert spec == {"pretrained_model_tag": "espnet/libritts_encodec_24k"}


def test_build_lace_model_config_rejects_task_built_model_block():
    """A model block without ``_target_`` is not a LACE spec."""
    with pytest.raises(ValueError, match="model._target_"):
        build_lace_model_config({"codec": "encodec", "codec_conf": {}})


@pytest.mark.parametrize(
    "source",
    [
        {"pretrained_model_tag": "espnet/libritts_encodec_24k"},
        {"codec": "encodec", "codec_conf": {"sampling_rate": 120}},
    ],
)
def test_write_lace_model_config_creates_parents_and_round_trips(tmp_path, source):
    """A codec named by its id, or built fresh, is written as the built spec."""
    model_config = {
        "_target_": "espnet3.systems.lace.src.models.lace.LACE",
        "_convert_": "all",
        "freeze_codec_module_name": "encoder",
        "compression_model": COMPRESSION,
        **source,
    }
    output_path = tmp_path / "exp" / "nested" / MODEL_CONFIG_NAME

    written = write_lace_model_config(model_config, output_path)

    assert written == output_path
    assert yaml.safe_load(output_path.read_text()) == build_lace_model_config(
        model_config
    )


@pytest.mark.parametrize("layout", ["espnet2", "espnet3"])
def test_written_spec_of_a_local_codec_holds_its_architecture(tmp_path, layout):
    """A local bundle directory is written as the codec it holds, not as a path."""
    write_tiny_bundle(tmp_path / "bundle", layout=layout)
    config = _build_training_config(tmp_path)

    spec = yaml.safe_load(
        write_lace_model_config(config.model, tmp_path / MODEL_CONFIG_NAME).read_text()
    )

    assert spec == {
        "codec": "encodec",
        "codec_conf": build_tiny_codec_conf(),
        "task": TASK,
        "freeze_codec_module_name": "encoder",
        "compression_model": COMPRESSION,
    }


def test_written_spec_takes_the_task_of_an_espnet3_bundle(tmp_path):
    """An espnet3 bundle names its own task, which the ``task`` argument yields to."""
    write_tiny_bundle(tmp_path / "bundle", layout="espnet3")
    config = _build_training_config(tmp_path)
    config.model.task = "not.the.bundle.Task"

    spec = yaml.safe_load(
        write_lace_model_config(config.model, tmp_path / MODEL_CONFIG_NAME).read_text()
    )

    assert spec["task"] == TASK
    LACE(**spec)


def test_written_spec_keeps_the_task_argument_for_an_espnet2_bundle(tmp_path):
    """An espnet2 zoo model names no task, so the model block's ``task`` is kept."""
    write_tiny_bundle(tmp_path / "bundle", layout="espnet2")
    config = _build_training_config(tmp_path)
    config.model.task = TASK

    spec = yaml.safe_load(
        write_lace_model_config(config.model, tmp_path / MODEL_CONFIG_NAME).read_text()
    )

    assert spec["task"] == TASK
    assert list(spec).count("task") == 1


def test_written_spec_drops_the_legacy_dac_discriminator_keys(tmp_path):
    """The spec holds the config the codec was built from, after the DAC cleanup."""
    bundle = tmp_path / "bundle"
    (bundle / "exp").mkdir(parents=True)
    (bundle / "exp" / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "codec": "dac",
                "codec_conf": {
                    "discriminator_params": {
                        "scales": 3,
                        "scale_downsample_pooling": "AvgPool1d",
                        "msmpmb_discriminator_params": {"rates": []},
                    }
                },
            }
        )
    )
    (bundle / "meta.yaml").write_text(
        yaml.safe_dump(
            {
                "files": {"model_file": "exp/model.pth"},
                "yaml_files": {"train_config": "exp/config.yaml"},
            }
        )
    )
    config = _build_training_config(tmp_path)

    spec = yaml.safe_load(
        write_lace_model_config(config.model, tmp_path / MODEL_CONFIG_NAME).read_text()
    )

    assert spec["codec"] == "dac"
    assert spec["codec_conf"] == {
        "discriminator_params": {"msmpmb_discriminator_params": {"rates": []}}
    }


@pytest.mark.parametrize("missing", ["codec", "codec_conf"])
def test_written_spec_keeps_the_directory_of_a_bundle_it_cannot_describe(
    tmp_path, missing, caplog
):
    """A bundle that leaves its codec to espnet2's defaults stays a path."""
    bundle = tmp_path / "bundle"
    (bundle / "exp").mkdir(parents=True)
    model_config = {"codec": "encodec", "codec_conf": build_tiny_codec_conf()}
    del model_config[missing]
    (bundle / "exp" / "config.yaml").write_text(yaml.safe_dump(model_config))
    (bundle / "meta.yaml").write_text(
        yaml.safe_dump(
            {
                "files": {"model_file": "exp/model.pth"},
                "yaml_files": {"train_config": "exp/config.yaml"},
            }
        )
    )
    config = _build_training_config(tmp_path)

    with caplog.at_level("WARNING"):
        spec = yaml.safe_load(
            write_lace_model_config(
                config.model, tmp_path / MODEL_CONFIG_NAME
            ).read_text()
        )

    assert spec == build_lace_model_config(config.model)
    assert "loads only where that directory exists" in caplog.text


def test_write_lace_model_config_rejects_a_missing_bundle_directory(tmp_path):
    """A local codec that is not there is reported before training starts."""
    config = _build_training_config(tmp_path)
    with pytest.raises(FileNotFoundError, match="meta.yaml"):
        write_lace_model_config(config.model, tmp_path / MODEL_CONFIG_NAME)


@pytest.mark.parametrize("layout", ["espnet2", "espnet3"])
def test_written_spec_rebuilds_the_trained_architecture(tmp_path, layout):
    """The spec rebuilds the fine-tuned layout once the base codec is gone."""
    write_tiny_bundle(tmp_path / "bundle", layout=layout, lightning=True)
    config = _build_training_config(tmp_path)
    trained = LACE(**build_lace_model_config(config.model))
    spec = yaml.safe_load(
        write_lace_model_config(config.model, tmp_path / MODEL_CONFIG_NAME).read_text()
    )
    shutil.rmtree(tmp_path / "bundle")

    rebuilt = LACE(**spec)
    rebuilt.load_state_dict(trained.state_dict(), strict=True)

    assert "pretrained_model_dir" not in spec
    assert list(rebuilt.state_dict()) == list(trained.state_dict())


# ---------------- _build_trainer ----------------


def test_build_trainer_uses_gan_path_for_gan_model(tmp_path, monkeypatch):
    """An ``AbsGANESPnetModel`` gets the GAN trainer."""
    config = _build_training_config(tmp_path)
    monkeypatch.setattr(sysmod, "instantiate", lambda model_config: DummyGANModel())
    monkeypatch.setattr(
        sysmod,
        "build_gan_trainer",
        lambda c, model: "gan_trainer" if isinstance(model, DummyGANModel) else None,
    )
    system = LACESystem(training_config=config)
    assert system._build_trainer() == "gan_trainer"


def test_build_trainer_keeps_freeze_param_out_of_the_model_constructor(
    tmp_path, monkeypatch
):
    """The model is built without ``freeze_param``, which stays in the config."""
    config = _build_training_config(tmp_path)
    config.model.freeze_param = ["generator"]
    seen = {}

    def instantiate(model_config):
        """Record the constructor config and return a GAN model."""
        seen["keys"] = sorted(model_config)
        return DummyGANModel()

    monkeypatch.setattr(sysmod, "instantiate", instantiate)
    monkeypatch.setattr(sysmod, "build_gan_trainer", lambda c, model: c)
    system = LACESystem(training_config=config)

    trainer_config = system._build_trainer()

    assert "freeze_param" not in seen["keys"]
    assert "compression_model" in seen["keys"]
    assert list(trainer_config.model.freeze_param) == ["generator"]


def test_freeze_param_freezes_the_selected_parameters_of_a_lace_model(tmp_path):
    """A ``model.freeze_param`` selector reaches the built LACE model."""
    write_tiny_bundle(tmp_path / "bundle")
    config = build_gan_training_config(tmp_path / "exp")
    config.model = {
        "_target_": "espnet3.systems.lace.src.models.lace.LACE",
        "_convert_": "all",
        "pretrained_model_dir": str(tmp_path / "bundle"),
        "freeze_param": ["codec.generator.decoder"],
        "compression_model": COMPRESSION,
    }
    config.best_model_criterion = [["valid/loss", 1, "min"]]
    config.trainer = {
        "accelerator": "cpu",
        "devices": 1,
        "num_nodes": 1,
        "max_epochs": 1,
        "log_every_n_steps": 1,
        "logger": {
            "_target_": "lightning.pytorch.loggers.TensorBoardLogger",
            "save_dir": str(tmp_path / "tb"),
            "name": "lace_test",
        },
    }
    system = LACESystem(training_config=config)

    model = system._build_trainer().model.model

    decoder = list(model.codec.generator.decoder.parameters())
    encoder = list(model.codec.generator.encoder.parameters())
    assert decoder and not any(p.requires_grad for p in decoder)
    assert encoder and all(p.requires_grad for p in encoder)


def test_build_trainer_uses_plain_path_for_non_gan_model(tmp_path, monkeypatch):
    """Any other model gets the plain Lightning trainer."""
    config = _build_training_config(
        tmp_path, trainer={"max_epochs": 1}, best_model_criterion=[]
    )
    monkeypatch.setattr(sysmod, "instantiate", lambda model_config: nn.Linear(1, 1))
    monkeypatch.setattr(sysmod, "build_gan_trainer", lambda c, m: "gan_trainer")
    recorded = {}
    monkeypatch.setattr(
        sysmod, "ESPnetLightningModule", lambda model, c: ("lit", type(model))
    )
    monkeypatch.setattr(
        sysmod,
        "ESPnet3LightningTrainer",
        lambda **kwargs: recorded.update(kwargs) or "plain_trainer",
    )
    system = LACESystem(training_config=config)

    assert system._build_trainer() == "plain_trainer"
    assert recorded["model"] == ("lit", nn.Linear)
    assert recorded["exp_dir"] == str(tmp_path / "exp")


# ---------------- collect_stats / train ----------------


def test_collect_stats_runs_pipeline(tmp_path, monkeypatch):
    """``collect_stats`` prepares the runtime and runs the trainer's stats pass."""
    config = _build_training_config(
        tmp_path,
        stats_dir=str(tmp_path / "stats"),
        seed=777,
        parallel={"backend": "dummy"},
    )
    trainer = _DummyTrainer()
    calls = _patch_runtime(monkeypatch, trainer)
    system = LACESystem(training_config=config)

    system.collect_stats()

    assert trainer.collect_stats_called
    assert calls["parallel"] == config.parallel
    assert calls["seed"] == 777
    assert calls["precision"] == "high"
    assert (tmp_path / "exp").is_dir()
    assert (tmp_path / "stats").is_dir()


def test_train_writes_spec_then_fits_with_fit_kwargs(tmp_path, monkeypatch):
    """``train`` writes ``lace_model.yaml`` and forwards the ``fit`` block."""
    write_tiny_bundle(tmp_path / "bundle")
    config = _build_training_config(tmp_path, seed=123, fit={"ckpt_path": "last"})
    trainer = _DummyTrainer()
    calls = _patch_runtime(monkeypatch, trainer)
    system = LACESystem(training_config=config)

    system.train()

    spec_path = tmp_path / "exp" / MODEL_CONFIG_NAME
    assert spec_path.is_file()
    assert yaml.safe_load(spec_path.read_text()) == {
        "codec": "encodec",
        "codec_conf": build_tiny_codec_conf(),
        "task": TASK,
        "freeze_codec_module_name": "encoder",
        "compression_model": COMPRESSION,
    }
    assert trainer.fit_called
    assert trainer.fit_kwargs == {"ckpt_path": "last"}
    assert calls["seed"] == 123
    assert "parallel" not in calls


def test_train_with_null_stats_dir_and_empty_fit(tmp_path, monkeypatch):
    """A null ``stats_dir`` and an empty ``fit`` block are fine."""
    write_tiny_bundle(tmp_path / "bundle")
    config = _build_training_config(tmp_path, stats_dir=None, fit={})
    trainer = _DummyTrainer()
    _patch_runtime(monkeypatch, trainer)
    system = LACESystem(training_config=config)

    system.train()

    assert trainer.fit_kwargs == {}
    assert (tmp_path / "exp" / MODEL_CONFIG_NAME).is_file()


@pytest.mark.parametrize("stage", ["train", "collect_stats"])
def test_stages_reject_task_configs(tmp_path, monkeypatch, stage):
    """Both stages refuse a config that sets ``task``."""
    config = _build_training_config(
        tmp_path, task="espnet2.tasks.gan_codec.GANCodecTask"
    )
    _patch_runtime(monkeypatch, _DummyTrainer())
    system = LACESystem(training_config=config)
    with pytest.raises(ValueError, match="leave `task:` unset"):
        getattr(system, stage)()
    assert not (tmp_path / "exp" / MODEL_CONFIG_NAME).exists()


@pytest.mark.parametrize("stage", ["train", "collect_stats"])
def test_stages_reject_positional_arguments(tmp_path, stage):
    """Both stages refuse call arguments."""
    system = LACESystem(training_config=_build_training_config(tmp_path))
    with pytest.raises(TypeError, match="does not accept arguments"):
        getattr(system, stage)("unexpected")
