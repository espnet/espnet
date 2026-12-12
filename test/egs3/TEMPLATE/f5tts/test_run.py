"""Tests for the egs3/TEMPLATE/f5tts scaffold configs and the recipe's launch."""

import inspect
from pathlib import Path

import pytest
from hydra.utils import get_class
from omegaconf import OmegaConf

from espnet3.contract.inference import load_inference_contract
from espnet3.contract.stages import stage_names
from espnet3.systems.f5tts.system import F5TTSSystem
from espnet3.systems.launch import build_parser, launch
from espnet3.utils.config_utils import load_and_merge_config, load_default_config
from espnet3.utils.stage_configs import ConfigError

PACKAGE = "egs3.TEMPLATE.f5tts"


def test_the_stages_run_manifest_consumers_after_create_dataset() -> None:
    """Execution follows the declared order, whatever order ``--stages`` is given in."""
    assert stage_names(F5TTSSystem) == [
        "create_dataset",
        "remove_long_short",
        "create_token_list",
        "collect_stats",
        "train",
        "infer",
        "measure",
        "pack_model",
        "upload_model",
        "pack_demo",
        "upload_demo",
    ]


def test_parser_accepts_the_stage_names_and_config_options() -> None:
    """The parser takes the F5-TTS stage names and one config path per role."""
    parser = build_parser(F5TTSSystem)
    args = parser.parse_args(
        [
            "--stages",
            "remove_long_short",
            "create_token_list",
            "--training_config",
            "conf/training.yaml",
            "--demo_config",
            "conf/demo.yaml",
        ]
    )

    assert args.stages == ["remove_long_short", "create_token_list"]
    assert args.training_config == Path("conf/training.yaml")
    assert args.demo_config == Path("conf/demo.yaml")
    assert args.publication_config is None


def test_training_scaffold_names_the_keys_and_sets_no_model() -> None:
    """The template names the keys and the F5-TTS schedule; a recipe adds the rest."""
    config = load_default_config("training.yaml", PACKAGE)

    # No ESPnet2 task bridge: an F5-TTS recipe instantiates `model._target_`.
    assert config.task is None
    for key in ("model", "dataloader"):
        assert key in config
        assert config[key] is None
    # The optimizer and the schedule are the F5-TTS defaults, shared by every
    # recipe; the decay spans the recipe's own `trainer.max_steps`.
    plain = OmegaConf.to_container(config, resolve=False)
    assert plain["optimizer"] == {
        "_target_": "torch.optim.AdamW",
        "lr": 7.5e-5,
        "betas": [0.9, 0.999],
        "weight_decay": 0.01,
    }
    assert plain["scheduler"] == {
        "_target_": (
            "espnet3.components.schedulers.linear_warmup_decay.LinearWarmupDecayLR"
        ),
        "warmup_steps": 20000,
        "total_steps": "${trainer.max_steps}",
    }
    assert plain["scheduler_interval"] == "step"
    assert "max_steps" not in plain["trainer"]
    # The dataset scaffold hands DataOrganizer its preprocessor as a config, so
    # it can pass `train=` itself; a recipe fills in the splits.
    dataset = config.dataset
    assert dataset._target_ == "espnet3.components.data.data_organizer.DataOrganizer"
    assert dataset._recursive_ is False
    for key in ("train", "valid", "test", "preprocessor"):
        assert dataset[key] is None
    assert config.trainer.accelerator == "auto"
    assert config.parallel.n_workers == 1


def test_inference_scaffold_rebuilds_the_model_from_the_trained_config() -> None:
    """Template inference builds the engine from ``${exp_dir}/config.yaml``."""
    config = load_default_config("inference.yaml", PACKAGE)

    # The engine is named directly; the shared runner needs no wrapper.
    assert config.model._target_ == "espnet3.systems.f5tts.src.inference.F5TTSInference"
    model = OmegaConf.to_container(config.model, resolve=False)
    # `train` writes config.yaml beside the checkpoint; no training file is named.
    assert model["train_config"] == "${exp_dir}/config.yaml"
    assert model["checkpoint_path"] == "${exp_dir}/last.ckpt"
    assert model["use_ema"] is True
    # The runner reads the three inputs by name and checks them, and the
    # returned waveform, against the contract; nothing else shapes the output.
    assert list(config.input_key) == ["text", "reference_speech", "reference_text"]
    assert "output_fn" not in config
    assert "output_artifacts" not in config
    assert "output_keys" not in config
    assert config.batch_size is None
    assert (
        config.provider._target_
        == "espnet3.systems.base.inference_provider.InferenceProvider"
    )
    assert (
        config.runner._target_
        == "espnet3.systems.base.inference_runner.InferenceRunner"
    )


def test_inference_scaffold_declares_the_contract_the_engine_is_called_with() -> None:
    """The YAML contract names the arguments ``F5TTSInference`` is called with.

    The runner checks the YAML and calls the engine with the declared inputs
    by name, so the two must not drift apart.
    """
    config = load_default_config("inference.yaml", PACKAGE)
    engine_class = get_class(config.model._target_)

    contract = load_inference_contract(OmegaConf.to_container(config.contract))
    assert [(f.name, f.kind, f.optional, f.label) for f in contract.inputs] == [
        ("text", "text", False, "Text to synthesize"),
        ("reference_speech", "audio", False, "Reference speech (voice to clone)"),
        ("reference_text", "text", False, "Reference transcript"),
    ]
    assert [(f.name, f.kind, f.label) for f in contract.outputs] == [
        ("wav", "audio", "Synthesized speech")
    ]
    contract.validate_input_keys(list(config.input_key))  # raises on mismatch
    call_arguments = inspect.signature(engine_class.__call__).parameters
    assert all(field.name in call_arguments for field in contract.inputs)

    # The reference reaches the model at the vocoder's rate, first channel
    # only (a stereo recording is reduced, not rejected); the waveform comes
    # back at the same rate, mono.
    raw = OmegaConf.to_container(config.contract)
    assert raw["inputs"]["reference_speech"] == {
        "kind": "audio",
        "label": "Reference speech (voice to clone)",
        "sample_rate": 24000,
        "channels": 1,
        "normalize": ["first_channel"],
    }
    assert raw["outputs"]["wav"] == {
        "kind": "audio",
        "label": "Synthesized speech",
        "sample_rate": 24000,
        "channels": 1,
    }


def test_metrics_scaffold_is_the_f5tts_protocol() -> None:
    """WER, speaker similarity and UTMOS through VERSA; the references from the data."""
    config = load_default_config("metrics.yaml", PACKAGE)

    assert config.dataset is None  # a recipe names its test sets
    (entry,) = config.metrics
    assert entry.metric._target_ == "espnet3.components.metrics.versa.VersaMetric"
    assert [s.name for s in entry.metric.score_config] == [
        "fwhisper_wer",
        "speaker",
        "pseudo_mos",
    ]
    assert OmegaConf.to_container(entry.inputs) == {
        "wav": "wav",
        "ref": "dataset:ref_wav_path",
        "text": "dataset:text",
    }
    assert list(entry.metric.outputs) == [
        "fwhisper_wer",
        "fwhisper_cer",
        "spk_similarity",
        "utmos",
    ]


def test_metrics_scaffold_binds_the_inference_declaration() -> None:
    """``wav`` is the model's audio output; the references are dataset columns."""
    from hydra.utils import instantiate

    from espnet3.contract.metrics import check_metric_inputs

    metrics_config = load_default_config("metrics.yaml", PACKAGE)
    inference_config = load_default_config("inference.yaml", PACKAGE)
    (entry,) = metrics_config.metrics
    metric = instantiate(entry.metric)

    # The metric's `wav` input is the field the model returns and the infer
    # stage writes; the metrics config binds it to that SCP stem.
    contract = load_inference_contract(
        OmegaConf.to_container(inference_config.contract)
    )
    assert [f.name for f in contract.outputs] == ["wav"]
    assert check_metric_inputs(metric, entry.inputs) == {
        "wav": "wav",
        "ref": "dataset:ref_wav_path",
        "text": "dataset:text",
    }
    assert [f.name for f in metric.outputs] == [
        "fwhisper_wer",
        "fwhisper_cer",
        "spk_similarity",
        "utmos",
    ]


def test_load_and_merge_config_user_overrides_template_defaults(tmp_path) -> None:
    """A recipe config overrides the template's values and keeps the rest."""
    user = tmp_path / "training_small.yaml"
    user.write_text(
        "model:\n"
        "  _target_: espnet3.systems.f5tts.src.f5tts.F5TTS\n"
        "  hidden_size: 768\n"
        "trainer:\n"
        "  max_steps: 600000\n",
        encoding="utf-8",
    )

    config = load_and_merge_config(user, "training.yaml", default_package=PACKAGE)

    assert config.exp_tag == "training_small"
    assert config.model.hidden_size == 768
    assert config.model._target_ == "espnet3.systems.f5tts.src.f5tts.F5TTS"
    assert config.trainer.max_steps == 600000
    # Scaffold values the user config did not touch are kept.
    assert config.trainer.accelerator == "auto"
    assert config.parallel.env == "local"


def test_load_and_merge_config_none_path_returns_none() -> None:
    """No config path gives no config."""
    assert load_and_merge_config(None, "demo.yaml", default_package=PACKAGE) is None


@pytest.mark.parametrize(
    "stage",
    ["remove_long_short", "create_token_list", "train", "infer", "pack_model"],
)
def test_launch_refuses_a_stage_without_its_config(stage) -> None:
    """``launch`` refuses a stage whose config role was not passed."""
    with pytest.raises(ConfigError, match="No saved or supplied config"):
        launch(F5TTSSystem, argv=["--stages", stage])


def test_launch_runs_the_data_and_training_stages(recipe_dir) -> None:
    """``run.py`` runs the recipe from manifests to a trained checkpoint.

    The stages are given out of order on purpose: execution follows the
    system's declared order. ``collect_stats`` and ``train`` build the data pipeline
    the way a real run does, so the template's ``dataset`` scaffold has to
    hand ``DataOrganizer`` the preprocessor as a config (``_recursive_:
    false``): Hydra would otherwise build ``CommonPreprocessor`` first, without
    the ``train`` argument it needs.
    """
    import numpy as np
    import soundfile as sf
    import yaml

    manifest_dir = recipe_dir / "data" / "manifest"
    manifest_dir.mkdir()
    for split in ("train", "valid"):
        rows = []
        for name, seconds in (("short", 0.5), ("mid", 2.0)):
            wav_path = recipe_dir / "data" / f"{split}_{name}.wav"
            sf.write(wav_path, np.zeros(int(seconds * 24000), dtype=np.float32), 24000)
            rows.append(f"{split}_{name}\t{wav_path}\tab cab\tspk\n")
        (manifest_dir / f"{split}.tsv").write_text("".join(rows), encoding="utf-8")
    (recipe_dir / "data" / "token_list" / "tokens.txt").unlink()
    # One optimizer step is enough to prove the pipeline; the fixture's
    # checkpoint is replaced by the one this run writes.
    training_yaml = recipe_dir / "conf" / "training.yaml"
    config = yaml.safe_load(training_yaml.read_text(encoding="utf-8"))
    config["trainer"]["max_steps"] = 1
    config["scheduler"]["warmup_steps"] = 0  # the schedule spans max_steps
    training_yaml.write_text(yaml.safe_dump(config), encoding="utf-8")
    (recipe_dir / "exp" / "training" / "last.ckpt").unlink()

    launch(
        F5TTSSystem,
        argv=[
            "--stages",
            "train",
            "collect_stats",
            "create_token_list",
            "remove_long_short",
            "--training_config",
            "conf/training.yaml",
        ],
    )

    filtered = (recipe_dir / "data" / "manifest_filtered" / "train.tsv").read_text()
    assert [line.split("\t")[0] for line in filtered.splitlines()] == ["train_mid"]
    tokens = (recipe_dir / "data" / "token_list" / "tokens.txt").read_text()
    assert tokens.splitlines() == [
        "<blank>",
        "<unk>",
        "a",
        "b",
        "<space>",
        "c",
        "<sos/eos>",
    ]
    exp_dir = recipe_dir / "exp" / "training"
    assert (exp_dir / "stats" / "train" / "feats_shape").is_file()
    assert (exp_dir / "stats" / "valid" / "feats_shape").is_file()
    # train wrote the config beside the checkpoint it produced.
    assert (exp_dir / "config.yaml").is_file()
    assert (exp_dir / "last.ckpt").is_file()
