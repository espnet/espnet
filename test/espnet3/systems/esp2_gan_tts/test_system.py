"""Tests for espnet3.systems.esp2_gan_tts.system (ESP2GANTTSSystem)."""

import ast
import logging
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import espnet3.systems.base.gan_system as gan_sysmod
import espnet3.systems.esp2_gan_tts.system as sysmod
from espnet2.train.abs_gan_espnet_model import AbsGANESPnetModel
from espnet3.contract.stages import stage_log_dir
from espnet3.systems.base.gan_system import BaseGANSystem
from espnet3.systems.esp2_gan_tts.system import ESP2GANTTSSystem

# ===============================================================
# Test Case Summary
# ===============================================================
#
# GAN trainer (the shared stages are tested in systems/base/test_gan_system.py)
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_gan_models_get_the_gan_tts_trainer     | An AbsGANESPnetModel is      |
# |                          | wrapped by this system's build_gan_trainer.      |
#
# Stage declaration
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_declares_the_stage_order               | The twelve stages, with      |
# |                          | compute_xvectors right after create_dataset.     |
# | test_does_not_import_another_system         | The package imports only     |
# |                          | itself and systems/base from espnet3.systems.    |
# | test_stage_log_dirs_follow_the_training_config | Each data stage logs under|
# |                          | its save_path, compute_xvectors under xvector's. |
#
# remove_long_short / create_token_list
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_manifest_stages_call_their_functions   | Each stage method hands the  |
# |                          | training config to this system's stage function. |
# | test_manifest_stages_reject_stage_args      | Stage arguments raise.       |
#
# compute_xvectors
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_compute_xvectors_runs_each_split       | One provider/runner pair per |
# |                          | split, wired with the manifest and output dirs.  |
# | test_compute_xvectors_accepts_single_split  | splits: "train" is treated   |
# |                                             | as ["train"].                |
# | test_compute_xvectors_default_manifest      | Without manifest_paths the   |
# |                          | stage reads data/manifest/{split}.tsv.           |
# | test_compute_xvectors_null_manifest_paths   | An explicit null mapping     |
# |                                             | falls back the same way.     |
# | test_compute_xvectors_requires_config       | Missing xvector/save_path    |
# |                                             | raise RuntimeError.          |
# | test_compute_xvectors_missing_manifest      | A nonexistent manifest       |
# |                                             | raises RuntimeError.         |
# | test_compute_xvectors_rejects_empty_manifest | An empty manifest raises.   |
# | test_compute_xvectors_sets_parallel         | A parallel config section is |
# |                                             | forwarded to set_parallel.   |
# | test_compute_xvectors_rejects_stage_args    | Stage arguments raise.       |
# | test_compute_xvectors_counts_merged_results | The merged shard records are |
# |                                             | counted by status.           |


# ---------------------------------------------------------------
# GAN trainer
# ---------------------------------------------------------------


class _FakeGANModel(AbsGANESPnetModel):
    def forward(self, forward_generator: bool = True, **batch):
        raise NotImplementedError

    def collect_feats(self, **batch):
        raise NotImplementedError


def test_gan_models_get_the_gan_tts_trainer(tmp_path, monkeypatch):
    """A GAN-TTS model goes through this system's ``build_gan_trainer``."""
    config = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "best_model_criterion": [["valid/loss", 3, "min"]],
            "trainer": {"accelerator": "cpu"},
            "model": {"_target_": "dummy.Model"},
        }
    )
    model = _FakeGANModel()
    monkeypatch.setattr(gan_sysmod, "_instantiate_model", lambda cfg: model)

    seen = []
    monkeypatch.setattr(
        sysmod,
        "build_gan_trainer",
        lambda cfg, m: seen.append((cfg, m)) or "gan-tts-trainer",
    )

    system = ESP2GANTTSSystem(training_config=config)

    assert system._build_trainer() == "gan-tts-trainer"
    assert seen == [(config, model)]


# ---------------------------------------------------------------
# Stage declaration
# ---------------------------------------------------------------


def test_declares_the_stage_order():
    """The system declares its own twelve stages on top of BaseGANSystem."""
    assert issubclass(ESP2GANTTSSystem, BaseGANSystem)
    assert [
        (spec.name, spec.config, spec.log_dir) for spec in ESP2GANTTSSystem.stages
    ] == [
        ("create_dataset", "training", "data_dir"),
        ("compute_xvectors", "training", "xvector.save_path"),
        ("remove_long_short", "training", "remove_long_short.save_path"),
        ("create_token_list", "training", "create_token_list.save_path"),
        ("collect_stats", "training", "stats_dir"),
        ("train", "training", "exp_dir"),
        ("infer", "inference", "inference_dir"),
        ("measure", "metrics", "metrics_dir"),
        ("pack_model", ("training", "publication"), "pack_model.meta_dir"),
        ("upload_model", "publication", "pack_model.meta_dir"),
        ("pack_demo", "demo", "pack.out_dir"),
        ("upload_demo", "demo", "pack.out_dir"),
    ]


def test_does_not_import_another_system():
    """The package imports nothing from another system under espnet3.systems."""
    allowed = {"base", "esp2_gan_tts", "launch"}
    foreign = []
    for path in sorted(Path(sysmod.__file__).parent.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for module in modules:
                parts = module.split(".")
                if parts[:2] == ["espnet3", "systems"] and len(parts) > 2:
                    if parts[2] not in allowed:
                        foreign.append((path.name, module))
    assert foreign == []


def test_stage_log_dirs_follow_the_training_config(tmp_path):
    """Each custom stage's log_dir points at its save_path in the training config."""
    config = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "remove_long_short": {"save_path": str(tmp_path / "filtered")},
            "create_token_list": {"save_path": str(tmp_path / "tokens")},
            "xvector": {"save_path": str(tmp_path / "xvectors")},
        }
    )
    system = ESP2GANTTSSystem(training_config=config)

    assert stage_log_dir(system, "compute_xvectors") == tmp_path / "xvectors"
    assert stage_log_dir(system, "remove_long_short") == tmp_path / "filtered"
    assert stage_log_dir(system, "create_token_list") == tmp_path / "tokens"
    assert stage_log_dir(system, "train") == tmp_path / "exp"

    # Without an xvector block the stage falls back to the default log dir.
    plain = ESP2GANTTSSystem(
        training_config=OmegaConf.create({"exp_dir": str(tmp_path / "exp2")})
    )
    assert stage_log_dir(plain, "compute_xvectors") == Path(tmp_path / "exp2")


# ---------------------------------------------------------------
# remove_long_short / create_token_list
# ---------------------------------------------------------------


@pytest.mark.parametrize("stage", ["remove_long_short", "create_token_list"])
def test_manifest_stages_call_their_functions(stage, monkeypatch):
    """Each stage method hands the training config to its stage function."""
    config = OmegaConf.create({"exp_dir": "exp"})
    seen = []
    monkeypatch.setattr(sysmod, stage, lambda cfg: seen.append(cfg))

    getattr(ESP2GANTTSSystem(training_config=config), stage)()

    assert seen == [config]


@pytest.mark.parametrize("stage", ["remove_long_short", "create_token_list"])
def test_manifest_stages_reject_stage_args(stage, monkeypatch):
    """Stages take no positional or keyword arguments."""
    monkeypatch.setattr(
        sysmod, stage, lambda cfg: pytest.fail("the stage must not run")
    )
    system = ESP2GANTTSSystem(training_config=OmegaConf.create({"exp_dir": "exp"}))

    with pytest.raises(TypeError):
        getattr(system, stage)("unexpected")
    with pytest.raises(TypeError):
        getattr(system, stage)(unexpected=True)


# ---------------------------------------------------------------
# compute_xvectors
# ---------------------------------------------------------------


class _RecordingRunner:
    """Stand-in for XVectorRunner that records how it was driven."""

    calls = []
    results = None

    def __init__(
        self,
        provider=None,
        batch_size=None,
        output_dir=None,
        shard_subdir="",
        resume=True,
    ):
        self.provider = provider
        self.batch_size = batch_size
        self.output_dir = output_dir
        self.shard_subdir = shard_subdir
        self.resume = resume

    def __call__(self, indices):
        type(self).calls.append(
            {
                "indices": list(indices),
                "batch_size": self.batch_size,
                "output_dir": str(self.output_dir),
                "shard_subdir": self.shard_subdir,
                "resume": self.resume,
                "config": self.provider.config,
                "params": dict(self.provider.params),
            }
        )
        if type(self).results is None:
            return [{"idx": i, "utt_id": f"u{i}", "status": "ok"} for i in indices]
        return type(self).results


def _xvector_manifest(tmp_path, name, n=2):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"u{i}\t/x{i}.wav\thello\t0\n" for i in range(n)), encoding="utf-8"
    )
    return path


def _xvector_system(tmp_path, monkeypatch, xvector=None, manifests=("train",)):
    _RecordingRunner.calls = []
    _RecordingRunner.results = None
    monkeypatch.setattr(sysmod, "XVectorRunner", _RecordingRunner)

    xvector_config = {
        "save_path": str(tmp_path / "x_vectors"),
        "splits": list(manifests),
        "manifest_paths": {
            split: str(_xvector_manifest(tmp_path, f"{split}.tsv"))
            for split in manifests
        },
    }
    if xvector is not None:
        xvector_config.update(xvector)
    config = OmegaConf.create(
        {"exp_dir": str(tmp_path / "exp"), "xvector": xvector_config}
    )
    return ESP2GANTTSSystem(training_config=config)


def test_compute_xvectors_runs_each_split(tmp_path, monkeypatch):
    """The x-vector stage runs the runner once per configured split."""
    system = _xvector_system(
        tmp_path,
        monkeypatch,
        xvector={
            "toolkit": "speechbrain",
            "pretrained_model": "speechbrain/spkrec-ecapa-voxceleb",
            "device": "cpu",
            "spk_embed_tag": "ecapa",
            "batch_size": 8,
        },
        manifests=("train", "valid"),
    )

    system.compute_xvectors()

    assert len(_RecordingRunner.calls) == 2
    first = _RecordingRunner.calls[0]
    assert first["indices"] == [0, 1]
    assert first["batch_size"] == 8
    # The provider reads toolkit/model/device from the training config itself;
    # the stage only tells it which manifest to read and where to write.
    assert set(first["params"]) == {"manifest_path", "xvector_dir"}
    assert first["params"]["manifest_path"].endswith("train.tsv")
    assert first["config"] is system.training_config
    # Embeddings land in one directory per split, tagged by the model; the
    # runner's shard bookkeeping goes beside them, under save_path/shards.
    assert first["params"]["xvector_dir"].endswith("ecapa_train")
    assert _RecordingRunner.calls[1]["params"]["xvector_dir"].endswith("ecapa_valid")
    assert first["output_dir"] == str(tmp_path / "x_vectors" / "shards")
    assert first["shard_subdir"] == "ecapa_train"
    assert first["resume"] is False


def test_compute_xvectors_accepts_single_split(tmp_path, monkeypatch):
    """A single split name is accepted in place of a list."""
    system = _xvector_system(tmp_path, monkeypatch)
    system.training_config.xvector.splits = "train"

    system.compute_xvectors()

    assert len(_RecordingRunner.calls) == 1


def test_compute_xvectors_default_manifest(tmp_path, monkeypatch):
    """Without manifest_paths the stage reads data/manifest/<split>.tsv."""
    monkeypatch.chdir(tmp_path)
    _xvector_manifest(tmp_path, "data/manifest/train.tsv")
    _RecordingRunner.calls = []
    _RecordingRunner.results = None
    monkeypatch.setattr(sysmod, "XVectorRunner", _RecordingRunner)

    config = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "xvector": {
                "save_path": str(tmp_path / "x_vectors"),
                "splits": ["train"],
            },
        }
    )
    ESP2GANTTSSystem(training_config=config).compute_xvectors()

    manifest_used = _RecordingRunner.calls[0]["params"]["manifest_path"]
    assert manifest_used.endswith("data/manifest/train.tsv")


def test_compute_xvectors_null_manifest_paths(tmp_path, monkeypatch):
    """``manifest_paths:`` left empty in YAML is None, not a missing key."""
    monkeypatch.chdir(tmp_path)
    _xvector_manifest(tmp_path, "data/manifest/train.tsv")
    system = _xvector_system(tmp_path, monkeypatch)
    system.training_config.xvector.manifest_paths = None

    system.compute_xvectors()

    manifest_used = _RecordingRunner.calls[0]["params"]["manifest_path"]
    assert manifest_used.endswith("data/manifest/train.tsv")


def test_compute_xvectors_requires_config(tmp_path, monkeypatch):
    """A training config without an ``xvector`` section is a RuntimeError."""
    monkeypatch.setattr(sysmod, "XVectorRunner", _RecordingRunner)

    no_xvector = ESP2GANTTSSystem(
        training_config=OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
    )
    with pytest.raises(RuntimeError, match="training_config.xvector must be set"):
        no_xvector.compute_xvectors()

    no_save_path = ESP2GANTTSSystem(
        training_config=OmegaConf.create(
            {"exp_dir": str(tmp_path / "exp"), "xvector": {"splits": ["train"]}}
        )
    )
    with pytest.raises(RuntimeError, match="xvector.save_path must be set"):
        no_save_path.compute_xvectors()


def test_compute_xvectors_missing_manifest(tmp_path, monkeypatch):
    """A manifest path that does not exist is a RuntimeError."""
    system = _xvector_system(tmp_path, monkeypatch)
    system.training_config.xvector.manifest_paths.train = str(tmp_path / "nope.tsv")

    with pytest.raises(RuntimeError, match="Manifest file not found"):
        system.compute_xvectors()


def test_compute_xvectors_rejects_empty_manifest(tmp_path, monkeypatch):
    """An empty manifest is a RuntimeError, not a silent no-op."""
    system = _xvector_system(tmp_path, monkeypatch)
    empty = tmp_path / "empty.tsv"
    empty.write_text("", encoding="utf-8")
    system.training_config.xvector.manifest_paths.train = str(empty)

    with pytest.raises(RuntimeError, match="No utterances found in manifest"):
        system.compute_xvectors()


def test_compute_xvectors_sets_parallel(tmp_path, monkeypatch):
    """The stage applies the training config's ``parallel`` section."""
    system = _xvector_system(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(sysmod, "set_parallel", lambda cfg: calls.append(cfg))
    system.training_config.parallel = OmegaConf.create({"env": "local"})

    system.compute_xvectors()

    assert calls == [system.training_config.parallel]


def test_compute_xvectors_rejects_stage_args(tmp_path, monkeypatch):
    """The x-vector stage takes no arguments either."""
    system = _xvector_system(tmp_path, monkeypatch)

    with pytest.raises(TypeError):
        system.compute_xvectors("unexpected")


def test_compute_xvectors_counts_merged_results(tmp_path, monkeypatch, caplog):
    """The merged shard records are counted by status for the log."""
    system = _xvector_system(tmp_path, monkeypatch)
    _RecordingRunner.results = [
        {"idx": 0, "utt_id": "u0", "status": "ok"},
        {"idx": 1, "utt_id": "u1", "status": "skipped"},
    ]

    with caplog.at_level(logging.INFO):
        system.compute_xvectors()

    assert len(_RecordingRunner.calls) == 1
    assert "(1 new, 1 skipped)" in caplog.text
