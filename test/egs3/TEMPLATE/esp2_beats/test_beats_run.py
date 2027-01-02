"""Tests for launching BEATs recipes and for the BEATs TEMPLATE configs."""

import importlib.util
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from espnet3.contract.stages import (
    roles,
    stage_log_dir,
    stage_names,
)
from espnet3.systems.esp2_beats.system import (
    INFERENCE_CONTEXT_KEYS,
    TOKENIZER_CONTEXT_KEYS,
    ESP2BeatsSystem,
)
from espnet3.systems.launch import build_parser, launch
from espnet3.utils.config_utils import load_and_merge_config, load_default_config
from espnet3.utils.run_utils import ConfigError
from espnet3.utils.stages_utils import resolve_stages

_REPO_ROOT = Path(__file__).resolve().parents[4]
_RUN_PY_FILES = [
    _REPO_ROOT / "egs3" / "audioset" / "esp2_beats" / "run.py",
    _REPO_ROOT / "egs3" / "mini_an4" / "esp2_beats" / "run.py",
]

# ===============================================================
# Test Case Summary
# ===============================================================
#
# stages
# | Test Name                                       | Description              |
# |-------------------------------------------------|--------------------------|
# | test_stage_order_puts_tokenizer_first           | Tokenizer before targets.|
# | test_all_runs_every_declared_stage              | Default / `all` stages.  |
# | test_parser_has_one_config_per_role             | Roles, no demo config.   |
# | test_train_tokenizer_logs_to_its_own_exp_dir    | Stage log directory.     |
#
# configs
# | Test Name                                       | Description              |
# |-------------------------------------------------|--------------------------|
# | test_training_defaults_reference_beats_tasks    | Tasks, optimizer, data.  |
# | test_training_defaults_export_at_train_end      | BeatsCheckpointExport.   |
# | test_tokenizer_defaults_freeze_the_teacher      | model.freeze_param.      |
# | test_iteration_context_is_left_to_training      | `???` context keys.      |
# | test_inference_defaults_use_tokenization_model  | Model, idx_key, dir.     |
# | test_metrics_defaults_score_codebook_usage      | CodebookUsage on target. |
# | test_publication_defaults_skip_large_artifacts  | No ckpt/targets in pack. |
# | test_training_and_inference_resolve_same_...    | target_dir.              |
# | test_scheduler_holds_final_lr_after_400k_steps  | LR hold.                 |
#
# launch
# | Test Name                                       | Description              |
# |-------------------------------------------------|--------------------------|
# | test_launch_requires_stage_configs              | measure / publication.   |
# | test_launch_resolves_template_configs           | Iteration 0 and 1 context|
# | test_launch_accepts_external_tokenizer_...      | infer without tokenizer. |
# | test_run_py_only_launches_as_a_script           | `__main__` guard.        |


def test_stage_order_puts_tokenizer_first():
    assert [spec.name for spec in ESP2BeatsSystem.stages] == [
        "create_dataset",
        "train_tokenizer",
        "infer",
        "collect_stats",
        "train",
        "measure",
        "pack_model",
        "upload_model",
    ]


def test_all_runs_every_declared_stage():
    """There is no composite stage: `all` is the declared stages, in order."""
    names = stage_names(ESP2BeatsSystem)
    # Without --stages the parser passes every declared stage.
    requested = build_parser(ESP2BeatsSystem).parse_args([]).stages
    assert resolve_stages(requested, names) == names
    assert resolve_stages(["train", "infer"], names) == ["infer", "train"]


def test_parser_has_one_config_per_role():
    assert roles(ESP2BeatsSystem) == (
        "training",
        "train_tokenizer",
        "inference",
        "metrics",
        "publication",
    )
    parser = build_parser(ESP2BeatsSystem)
    args = parser.parse_args(["--train_tokenizer_config", "conf/train_tokenizer.yaml"])
    assert args.train_tokenizer_config == Path("conf/train_tokenizer.yaml")
    # BEATs declares no demo stages, so there is no demo role either.
    with pytest.raises(SystemExit):
        parser.parse_args(["--demo_config", "conf/demo.yaml"])


def test_train_tokenizer_logs_to_its_own_exp_dir(tmp_path):
    system = ESP2BeatsSystem(
        training_config=OmegaConf.create({"exp_dir": str(tmp_path / "encoder")}),
        train_tokenizer_config=OmegaConf.create(
            {"tokenizer_exp_dir": str(tmp_path / "tokenizer")}
        ),
    )

    assert stage_log_dir(system, "train_tokenizer") == tmp_path / "tokenizer"
    assert stage_log_dir(system, "train") == tmp_path / "encoder"


@pytest.mark.parametrize(
    "config_name, task",
    [
        ("training.yaml", "espnet3.systems.esp2_beats.task.BeatsTask"),
        ("train_tokenizer.yaml", "espnet3.systems.esp2_beats.task.BeatsTokenizerTask"),
    ],
)
def test_training_defaults_reference_beats_tasks(config_name, task):
    config = load_default_config(config_name, "egs3.TEMPLATE.esp2_beats")

    assert config.task == task
    assert config.optimizer._target_ == "torch.optim.AdamW"
    assert (
        config.dataset._target_
        == "espnet3.components.data.data_organizer.DataOrganizer"
    )


@pytest.mark.parametrize(
    "config_name, export_name",
    [
        ("training.yaml", "beats_encoder_iter${iteration}.pt"),
        ("train_tokenizer.yaml", "beats_tokenizer_iter${iteration}.pt"),
    ],
)
def test_training_defaults_export_at_train_end(config_name, export_name):
    config = load_default_config(config_name, "egs3.TEMPLATE.esp2_beats")
    raw = OmegaConf.to_container(config, resolve=False)

    assert raw["export_path"] == "${exp_dir}/" + export_name
    assert raw["trainer"]["callbacks"] == [
        {
            "_target_": (
                "espnet3.systems.esp2_beats.src.callbacks.BeatsCheckpointExport"
            ),
            "exp_dir": "${exp_dir}",
            "output_path": "${export_path}",
        }
    ]
    assert raw["trainer"]["max_steps"] == 400000


def test_tokenizer_defaults_freeze_the_teacher():
    config = load_default_config("train_tokenizer.yaml", "egs3.TEMPLATE.esp2_beats")

    # Handled by ESPnetLightningModule; a top-level freeze_param is ignored.
    assert list(config.model.freeze_param) == ["teacher"]
    assert "freeze_param" not in config


@pytest.mark.parametrize(
    "config_name, keys",
    [
        ("train_tokenizer.yaml", ["iteration", "ssl_tag", "fbank_mean"]),
        ("inference.yaml", ["iteration", "fbank_mean", "fbank_std", "waveform_input"]),
    ],
)
def test_iteration_context_is_left_to_training(config_name, keys):
    config = load_default_config(config_name, "egs3.TEMPLATE.esp2_beats")

    for key in keys:
        assert OmegaConf.is_missing(config, key), key


def test_inference_defaults_use_tokenization_model():
    config = load_default_config("inference.yaml", "egs3.TEMPLATE.esp2_beats")

    assert (
        config.model._target_
        == "espnet3.systems.esp2_beats.src.tokenization_model.BeatsTokenizationModel"
    )
    assert config.idx_key == "idx"
    raw = OmegaConf.to_container(config, resolve=False)
    assert raw["inference_dir"] == "${exp_dir}/targets"


def test_metrics_defaults_score_codebook_usage():
    config = load_default_config("metrics.yaml", "egs3.TEMPLATE.esp2_beats")

    (entry,) = config.metrics
    assert entry.metric._target_.endswith("codebook_usage.CodebookUsage")
    assert entry.metric.codebook_size == 1024
    assert dict(entry.inputs) == {"target": "target"}


def test_publication_defaults_skip_large_artifacts():
    config = load_default_config("publication.yaml", "egs3.TEMPLATE.esp2_beats")

    exclude = list(config.pack_model.exclude)
    assert {"targets", "*.ckpt", "*.pth"} <= set(exclude)
    assert config.pack_model.readme.endswith(
        "TEMPLATE/esp2_beats/src/hf_model_readme.md"
    )


def test_training_and_inference_resolve_same_target_dir(tmp_path):
    training = load_and_merge_config(
        _write(tmp_path / "training.yaml", "exp_tag: run\n"),
        "training.yaml",
        default_package="egs3.TEMPLATE.esp2_beats",
    )
    inference = load_and_merge_config(
        _write(tmp_path / "inference.yaml", "exp_dir: ./exp/beats_iter0_base\n"),
        "inference.yaml",
        default_package="egs3.TEMPLATE.esp2_beats",
    )

    assert training.target_dir == "./exp/run/targets"
    assert inference.inference_dir == "./exp/beats_iter0_base/targets"


class _RecordingBeatsSystem(ESP2BeatsSystem):
    """ESP2BeatsSystem that keeps the instances ``launch()`` builds."""

    instances: list = []

    def __init__(self, **configs):
        super().__init__(**configs)
        type(self).instances.append(self)


def _launch(tmp_path, stages, **config_texts):
    """Run ``launch`` as a dry run on configs written under ``tmp_path``."""
    argv = ["--stages", *stages, "--dry_run"]
    for role, text in config_texts.items():
        path = _write(tmp_path / f"{role}.yaml", f"recipe_dir: {tmp_path}\n{text}")
        argv += [f"--{role}_config", str(path)]
    _RecordingBeatsSystem.instances.clear()
    launch(_RecordingBeatsSystem, conf_package="egs3.TEMPLATE.esp2_beats", argv=argv)
    return _RecordingBeatsSystem.instances[-1]


@pytest.mark.parametrize(
    "stages, role",
    [
        (["measure"], "metrics"),
        (["infer"], "inference"),
        (["train_tokenizer"], "train_tokenizer"),
    ],
)
def test_launch_requires_stage_configs(tmp_path, stages, role):
    with pytest.raises(ConfigError, match=f"{role}_config"):
        _launch(tmp_path, stages, training="iteration: 0\n")


def test_launch_resolves_template_configs_at_iteration_0(tmp_path):
    system = _launch(
        tmp_path,
        ["all"],
        training="fbank_mean: 1.5\nfbank_std: 2.5\n",
        train_tokenizer="",
        inference="",
        metrics="",
        # The default repo name is derived from an egs3/<corpus>/<system> path.
        publication="upload_model:\n  hf_repo: espnet/beats_test\n",
    )

    tokenizer, inference = system.train_tokenizer_config, system.inference_config
    assert system.training_config.exp_tag == "beats_iter0_base"
    # The tokenizer config is unused at iteration 0 but must still resolve.
    assert tokenizer.exp_tag == "beats_tokenizer_iter0_base"
    assert tokenizer.model.beats_teacher_ckpt_path is None
    assert tokenizer.model.encoder_conf.fbank_mean == 1.5
    assert inference.iteration == 0
    assert inference.model.fbank_std == 2.5
    assert inference.model.waveform_input is True
    assert inference.inference_dir == system.training_config.target_dir
    assert system.metrics_config.inference_dir == inference.inference_dir


def test_launch_resolves_template_configs_at_iteration_1(tmp_path):
    system = _launch(
        tmp_path,
        ["train_tokenizer", "infer"],
        training=(
            "iteration: 1\nssl_tag: tiny\nnum_device: 2\nwaveform_input: false\n"
            "teacher_ckpt_path: ${recipe_dir}/exp/beats_encoder_iter0.pt\n"
        ),
        train_tokenizer="",
        inference="",
    )

    tokenizer, inference = system.train_tokenizer_config, system.inference_config
    assert tokenizer.iteration == 1
    assert tokenizer.exp_tag == "beats_tokenizer_iter1_tiny"
    assert tokenizer.export_path.endswith(
        "exp/beats_tokenizer_iter1_tiny/beats_tokenizer_iter1.pt"
    )
    assert tokenizer.stats_dir == system.training_config.stats_dir
    assert tokenizer.trainer.devices == 2
    assert tokenizer.model.beats_teacher_ckpt_path == (
        f"{tmp_path}/exp/beats_encoder_iter0.pt"
    )
    assert tokenizer.model.model_conf.waveform_input is False
    assert inference.iteration == 1
    assert inference.model.waveform_input is False
    # infer keeps the encoder run, not the tokenizer run that precedes it.
    assert inference.exp_dir == system.training_config.exp_dir


def test_launch_accepts_external_tokenizer_without_tokenizer_config(tmp_path):
    system = _launch(
        tmp_path,
        ["infer"],
        training="iteration: 1\n",
        inference="model:\n  tokenizer_ckpt_path: /external/beats_tokenizer.pt\n",
    )

    assert system.train_tokenizer_config is None
    assert system.inference_config.model.tokenizer_ckpt_path == (
        "/external/beats_tokenizer.pt"
    )


@pytest.mark.parametrize("run_py", _RUN_PY_FILES, ids=lambda p: p.parents[1].name)
def test_run_py_only_launches_as_a_script(run_py):
    """A worker re-importing run.py must not start the pipeline again."""
    spec = importlib.util.spec_from_file_location("beats_recipe_run", run_py)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.ESP2BeatsSystem is ESP2BeatsSystem
    assert 'if __name__ == "__main__":' in run_py.read_text(encoding="utf-8")


def test_context_keys_for_inference_are_a_subset_of_the_tokenizer_ones():
    # The tokenizer has its own run, so only infer takes the encoder's.
    encoder_run = {"exp_tag", "exp_dir"}
    assert set(INFERENCE_CONTEXT_KEYS) - encoder_run <= set(TOKENIZER_CONTEXT_KEYS)


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "config_name, final_lr",
    [("training.yaml", 1.0e-5), ("train_tokenizer.yaml", 1.0e-6)],
)
def test_scheduler_holds_final_lr_after_400k_steps(config_name, final_lr):
    import torch
    from hydra.utils import instantiate

    config = load_default_config(config_name, "egs3.TEMPLATE.esp2_beats")
    optimizer = torch.optim.AdamW(
        [torch.nn.Parameter(torch.zeros(1))], lr=config.optimizer.lr
    )
    scheduler = instantiate(config.scheduler, optimizer=optimizer, _convert_="all")

    for step in (400_000, 400_001, 1_000_000):
        scheduler.last_epoch = step - 1
        assert scheduler.get_lr()[0] == pytest.approx(final_lr)
