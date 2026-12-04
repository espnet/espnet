"""Tests for espnet3.systems.launch: build_parser, launch, default_conf_package."""

import importlib.util
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf

from espnet3.contract.stages import StageSpec, list_roles
from espnet3.systems.base.system import BaseSystem
from espnet3.systems.launch import build_parser, default_conf_package, launch
from espnet3.utils.run_utils import ConfigError

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RECIPE_RUN_PY_FILES = [
    _REPO_ROOT / "egs3" / "mini_an4" / "esp2_asr" / "run.py",
    _REPO_ROOT / "egs3" / "librispeech_100" / "esp2_asr" / "run.py",
    _REPO_ROOT / "egs3" / "spgispeech" / "esp2_asr" / "run.py",
    _REPO_ROOT / "egs3" / "libritts" / "esp2_codec" / "run.py",
    _REPO_ROOT / "egs3" / "mini_an4" / "esp2_codec" / "run.py",
]


def _exec_run_py(path: Path, module_name: str):
    """Load and execute ``path`` as a module named ``module_name``.

    Mirrors how a Dask/DataLoader worker re-imports ``run.py`` under its
    own module name (never ``"__main__"``), as opposed to how a user
    actually invokes it as a script.
    """
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _RecordingSystem(BaseSystem):
    """A minimal system whose stages just record that they ran.

    ``launch()`` builds the instance internally, so tests that need to
    inspect it after the call read it back from ``instances``.
    """

    stages = (
        StageSpec(name="train", config="training", log_dir="exp_dir"),
        StageSpec(name="infer", config="inference", log_dir="inference_dir"),
    )
    instances: list = []

    def __init__(self, *, configs, exp_dir=None, stages_to_run=None):
        self.configs = configs
        self.exp_dir = exp_dir
        self.stages_to_run = stages_to_run
        self.calls = []
        type(self).instances.append(self)

    def train(self):
        self.calls.append("train")

    def infer(self):
        self.calls.append("infer")


@pytest.fixture
def stub_config_loading(monkeypatch):
    """Replace config loading with a no-op; record what role it was for.

    ``launch()``'s own orchestration (stage resolution, contract checks,
    system instantiation, delegating to ``run_stages``) is what these tests
    exercise; loading real packaged config files is independently tested
    elsewhere.
    """
    import espnet3.systems.launch as launch_module

    captured = {}

    def fake_load_and_merge_config(
        config_path, config_name, default_package=None, **kwargs
    ):
        captured.setdefault("default_package", default_package)
        captured.setdefault("loaded_for", []).append(config_name)
        return OmegaConf.create({})

    monkeypatch.setattr(
        launch_module, "load_and_merge_config", fake_load_and_merge_config
    )
    monkeypatch.setattr(
        launch_module, "configure_logging", lambda *a, **k: logging.getLogger("test")
    )
    monkeypatch.setattr(launch_module, "run_stages", lambda *a, **k: None)
    return captured


def test_build_parser_stages_choices_follow_declared_order():
    parser = build_parser(_RecordingSystem)
    action = next(a for a in parser._actions if a.dest == "stages")
    assert action.choices == ["train", "infer", "all"]


def test_build_parser_has_one_config_arg_per_declared_role():
    parser = build_parser(_RecordingSystem)
    args = parser.parse_args(["--training_config", "a.yaml"])
    for role in list_roles(_RecordingSystem):
        assert hasattr(args, f"{role}_config")
    assert str(args.training_config) == "a.yaml"


def test_build_parser_has_no_config_arg_for_an_undeclared_role():
    parser = build_parser(_RecordingSystem)
    assert "metrics" not in list_roles(_RecordingSystem)
    with pytest.raises(SystemExit):
        parser.parse_args(["--metrics_config", "b.yaml"])


def test_build_parser_rejects_unknown_stage_name():
    parser = build_parser(_RecordingSystem)
    with pytest.raises(SystemExit):
        parser.parse_args(["--stages", "decode"])


def test_build_parser_has_exp_dir_and_dry_run_args():
    parser = build_parser(_RecordingSystem)
    args = parser.parse_args(["--stages", "train", "--training_config", "a.yaml"])

    assert args.exp_dir is None
    assert args.dry_run is False


def test_build_parser_accepts_exp_dir_and_dry_run():
    parser = build_parser(_RecordingSystem)
    args = parser.parse_args(
        [
            "--stages",
            "train",
            "--training_config",
            "a.yaml",
            "--exp_dir",
            "./exp/my_run",
            "--dry_run",
        ]
    )

    assert args.exp_dir == "./exp/my_run"
    assert args.dry_run is True


def test_launch_passes_configs_and_exp_dir(stub_config_loading, tmp_path):
    _RecordingSystem.instances.clear()

    launch(
        _RecordingSystem,
        argv=[
            "--stages",
            "train",
            "--training_config",
            str(tmp_path / "training.yaml"),
            "--exp_dir",
            str(tmp_path / "exp" / "my_run"),
        ],
    )

    system = _RecordingSystem.instances[-1]
    assert system.exp_dir == str(tmp_path / "exp" / "my_run")
    assert "training" in system.configs
    assert system.configs["training"] is not None


def test_launch_passes_none_for_a_role_with_no_cli_config(
    stub_config_loading, tmp_path
):
    _RecordingSystem.instances.clear()

    launch(
        _RecordingSystem,
        argv=[
            "--stages",
            "train",
            "--training_config",
            str(tmp_path / "training.yaml"),
            "--exp_dir",
            str(tmp_path / "exp" / "my_run"),
        ],
    )

    system = _RecordingSystem.instances[-1]
    assert system.configs.get("inference") is None


def test_launch_requires_config_or_exp_dir_for_requested_stage(stub_config_loading):
    with pytest.raises(ConfigError, match="No saved or supplied config.*train"):
        launch(_RecordingSystem, argv=["--stages", "train"])


def test_launch_allows_a_missing_config_when_exp_dir_is_given(
    stub_config_loading, tmp_path
):
    # A directory pointing to an existing snapshot can replace a role config.
    directory = tmp_path / "exp" / "my_run"
    directory.mkdir(parents=True)
    OmegaConf.save(
        OmegaConf.create({"exp_dir": str(directory)}), directory / "train.yaml"
    )
    _RecordingSystem.instances.clear()

    launch(
        _RecordingSystem,
        argv=["--stages", "train", "--exp_dir", str(tmp_path / "exp" / "my_run")],
    )

    assert _RecordingSystem.instances[-1].stages_to_run == ["train"]


def test_launch_dry_run_does_not_run_stages(stub_config_loading, tmp_path):
    _RecordingSystem.instances.clear()
    launch(
        _RecordingSystem,
        argv=[
            "--stages",
            "train",
            "--training_config",
            str(tmp_path / "training.yaml"),
            "--dry_run",
        ],
    )
    assert _RecordingSystem.instances[-1].calls == []


def test_default_conf_package_derives_egs3_template_path():
    from espnet3.systems.esp2_asr.system import ASRSystem

    assert default_conf_package(ASRSystem) == "egs3.TEMPLATE.esp2_asr"


def test_launch_conf_package_overrides_the_derived_default(
    stub_config_loading, tmp_path
):
    launch(
        _RecordingSystem,
        conf_package="some.other.package",
        argv=[
            "--stages",
            "train",
            "--training_config",
            str(tmp_path / "training.yaml"),
        ],
    )
    assert stub_config_loading["default_package"] == "some.other.package"


class _CustomRoleSystem(BaseSystem):
    """A system declaring a custom config role outside the five standard ones."""

    stages = (StageSpec(name="finetune", config="finetuning"),)
    instances: list = []

    def __init__(self, *, configs, exp_dir=None, stages_to_run=None):
        self.configs = configs
        self.exp_dir = exp_dir
        self.stages_to_run = stages_to_run
        type(self).instances.append(self)

    def finetune(self):
        pass


def test_launch_passes_custom_role_config_to_constructor(stub_config_loading, tmp_path):
    """A custom role must reach system_cls(configs=...) keyed by its own name."""
    _CustomRoleSystem.instances.clear()
    launch(
        _CustomRoleSystem,
        argv=[
            "--stages",
            "finetune",
            "--finetuning_config",
            str(tmp_path / "finetuning.yaml"),
        ],
    )
    system = _CustomRoleSystem.instances[-1]
    assert "finetuning" in system.configs
    assert system.configs["finetuning"] is not None


def test_launch_inference_only_stage_runs_without_training_config(
    stub_config_loading, tmp_path
):
    """An inference-only request must not require --training_config."""
    _RecordingSystem.instances.clear()
    launch(
        _RecordingSystem,
        argv=[
            "--stages",
            "infer",
            "--inference_config",
            str(tmp_path / "inference.yaml"),
        ],
    )
    system = _RecordingSystem.instances[-1]
    # stub_config_loading stubs out run_stages itself (see its own docstring),
    # so this checks what launch() resolved and passed to the constructor,
    # not that infer() actually ran.
    assert system.stages_to_run == ["infer"]
    assert system.configs.get("training") is None
    assert system.configs["inference"] is not None


# ---------------------------------------------------------------------------
# Regression: recipe run.py must guard launch() with `if __name__ == "__main__"`
# ---------------------------------------------------------------------------
#
# Without the guard, a Dask (or DataLoader, on macOS with spawn) worker
# re-imports run.py under its own module name and re-runs the whole
# pipeline, racing the parent and locking an already-locked shard.


@pytest.mark.parametrize("run_py", _RECIPE_RUN_PY_FILES, ids=lambda p: p.parent.name)
def test_importing_run_py_does_not_execute_the_pipeline(run_py):
    assert run_py.is_file(), f"missing recipe entry point: {run_py}"
    with patch("espnet3.systems.launch.launch") as mock_launch:
        _exec_run_py(run_py, "espnet3_test_run_py_as_worker_import")
    mock_launch.assert_not_called()


def test_run_py_calls_launch_when_executed_as_a_script():
    """Running the file as a script (module name "__main__") calls launch()."""
    run_py = _RECIPE_RUN_PY_FILES[0]
    with patch("espnet3.systems.launch.launch") as mock_launch:
        _exec_run_py(run_py, "__main__")
    mock_launch.assert_called_once()


# ---------------------------------------------------------------------------
# Saved-config search wiring: per-stage directory flags -> cli_dir_overrides
# -> resolve_stage_configs -> system.stage_configs
# ---------------------------------------------------------------------------


class _MismatchedRoleSystem(BaseSystem):
    """A role name ("training") that does NOT match its stage's log_dir key

    ("exp_dir") - the realistic case (see design/config_tree_fix.md's own
    StageSpec examples). A naive `f"{role}_dir"` guess would miss this.
    """

    stages = (StageSpec(name="train", config="training", log_dir="exp_dir"),)
    instances: list = []

    def __init__(self, *, configs, exp_dir=None, stages_to_run=None):
        self.configs = configs
        self.exp_dir = exp_dir
        self.stages_to_run = stages_to_run
        type(self).instances.append(self)

    def train(self):
        pass


def test_build_parser_adds_exp_dir_flag_from_log_dir_key():
    parser = build_parser(_RecordingSystem)
    action = next(a for a in parser._actions if a.dest == "exp_dir")
    assert "--exp_dir" in action.option_strings or "--exp-dir" in action.option_strings


def test_build_parser_adds_flag_for_a_non_exp_dir_log_dir_key():
    parser = build_parser(_RecordingSystem)
    args = parser.parse_args(["--inference-dir", "/tmp/beam10"])
    assert args.inference_dir == "/tmp/beam10"


def test_launch_forwards_exp_dir_cli_value_despite_role_log_dir_mismatch(
    tmp_path, stub_config_loading
):
    """Regression: cli_dir_overrides must be built from the stage's actual

    canonical log_dir key (here "exp_dir"), not a guess like
    f"{role}_dir" (which would produce "training_dir" - nonexistent).
    """
    _MismatchedRoleSystem.instances.clear()
    captured = {}

    def fake_merge(system_cls, stages, configs_by_role, cli_dir_overrides, **kwargs):
        captured["cli_dir_overrides"] = dict(cli_dir_overrides)
        return ({"train": OmegaConf.create({})}, {"train": ()}, {"train"})

    with patch(
        "espnet3.systems.launch.resolve_stage_configs",
        side_effect=fake_merge,
    ):
        launch(
            _MismatchedRoleSystem,
            argv=["--stages", "train", "--exp_dir", str(tmp_path / "exp")],
        )

    assert captured["cli_dir_overrides"].get("exp_dir") == str(tmp_path / "exp")


def test_launch_resolved_stage_configs_reach_the_system(tmp_path, stub_config_loading):
    """The merged config launch() computes per stage must actually reach

    the running system, not be computed and discarded.
    """
    _RecordingSystem.instances.clear()
    sentinel = OmegaConf.create({"from_snapshot_merge": True})

    with patch(
        "espnet3.systems.launch.resolve_stage_configs",
        return_value=({"train": sentinel}, {"train": tuple(sentinel)}, {"train"}),
    ):
        launch(
            _RecordingSystem,
            argv=[
                "--stages",
                "train",
                "--training_config",
                str(tmp_path / "training.yaml"),
            ],
        )

    system = _RecordingSystem.instances[-1]
    assert system.stage_configs["train"] == sentinel


def test_publication_ci_configs_resolve_after_stage_inheritance(tmp_path, monkeypatch):
    """Resolve the publication CI configs without training or downloading data."""
    from espnet3.systems.esp2_asr.system import ASRSystem

    repo_root = Path(__file__).resolve().parents[3]
    recipe = repo_root / "egs3" / "mini_an4" / "esp2_asr"
    inference = (
        repo_root
        / "test_utils"
        / "egs3"
        / "integration_test"
        / "esp2_asr"
        / "conf"
        / "inference_publication.yaml"
    )
    monkeypatch.chdir(recipe)
    captured = {}

    def record_stages(*, system, **kwargs):
        captured.update(system.stage_configs)

    monkeypatch.setattr("espnet3.systems.launch.run_stages", record_stages)
    launch(
        ASRSystem,
        argv=[
            "--stages",
            "create_dataset",
            "train_tokenizer",
            "collect_stats",
            "train",
            "infer",
            "measure",
            "pack_model",
            "--training_config",
            "conf/training_asr_transformer.yaml",
            "--inference_config",
            str(inference),
            "--metrics_config",
            "conf/metrics.yaml",
            "--publication_config",
            "conf/publication.yaml",
            "--exp_dir",
            str(tmp_path / "exp"),
        ],
    )
    assert captured["infer"].inference_dir.endswith("/inference_publication")
    assert Path(captured["infer"].exp_dir) == tmp_path / "exp"
    assert captured["measure"].inference_dir == captured["infer"].inference_dir
    assert Path(captured["pack_model"].exp_dir) == tmp_path / "exp"


class _PrerequisiteConfigSystem(BaseSystem):
    stages = (
        StageSpec(name="train_tokenizer", config="tokenizer", log_dir="exp_dir"),
        StageSpec(name="collect_stats", config="stats", log_dir="stats_dir"),
        StageSpec(name="train", config="training", log_dir="exp_dir"),
    )
    instances: list = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.calls = []
        type(self).instances.append(self)

    def train_tokenizer(self):
        raise AssertionError("A preceding stage must not run")

    def collect_stats(self):
        raise AssertionError("A missing optional stage must not run")

    def train(self):
        self.calls.append(self.stage_configs["train_tokenizer"].tokenizer.model)


def test_train_reads_preceding_snapshot_without_running_or_saving_it(tmp_path, caplog):
    exp = tmp_path / "exp"
    exp.mkdir()
    saved = exp / "train_tokenizer.yaml"
    original = f"exp_dir: {exp}\ntokenizer:\n  model: existing.model\n"
    saved.write_text(original)
    config = tmp_path / "training.yaml"
    config.write_text(f"exp_dir: {exp}\n")
    with patch(
        "espnet3.systems.launch.load_and_merge_config",
        return_value=OmegaConf.load(config),
    ):
        launch(
            _PrerequisiteConfigSystem,
            argv=[
                "--stages",
                "train",
                "--training_config",
                str(config),
                "--exp_dir",
                str(exp),
            ],
        )
    system = _PrerequisiteConfigSystem.instances[-1]
    assert system.calls == ["existing.model"]
    assert saved.read_text() == original
    assert not (exp / "collect_stats.yaml").exists()
    assert not (exp / "config" / "train_tokenizer.yaml").exists()
    assert not (exp / "config" / "collect_stats.yaml").exists()
    assert (exp / "train.yaml").is_file()
    assert (exp / "config" / "train.yaml").is_file()
    assert "collect_stats" in caplog.text
    assert "no saved or supplied config" in caplog.text
