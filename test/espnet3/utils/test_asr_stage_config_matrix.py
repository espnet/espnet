"""Regression matrix for directory-tree ASR stage config resolution."""

import logging
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from espnet3.contract.stages import resolve_config_roles, stage_spec
from espnet3.systems.esp2_asr.system import ASRSystem
from espnet3.systems.launch import launch
from espnet3.utils.config_utils import load_and_merge_config
from espnet3.utils.stage_configs import resolve_stage_configs

_FIXTURES = (
    Path(__file__).resolve().parents[3]
    / "test_utils"
    / "espnet3"
    / "stage_config_matrix"
)
_CASES = OmegaConf.to_container(OmegaConf.load(_FIXTURES / "cases.yaml"))
_STAGES = list(_CASES)


@pytest.mark.parametrize(
    ("recipe", "training_file"),
    [
        ("mini_an4", "training_asr_transformer.yaml"),
        ("librispeech_100", "tuning/training_e_branchformer.yaml"),
    ],
)
@pytest.mark.parametrize("data_node", [None, "data/data_v1"])
def test_recipe_keeps_data_and_experiments_in_separate_trees(
    recipe, training_file, data_node
):
    conf = _FIXTURES.parents[2] / "egs3" / recipe / "esp2_asr" / "conf"
    configs = {
        role: load_and_merge_config(
            conf / filename, f"{role}.yaml", "egs3.TEMPLATE.esp2_asr", resolve=False
        )
        for role, filename in (
            ("training", training_file),
            ("inference", "inference.yaml"),
            ("metrics", "metrics.yaml"),
        )
    }
    overrides = {"data_dir": data_node} if data_node else {}
    stages, _, _ = resolve_stage_configs(
        ASRSystem, ["collect_stats", "train", "infer", "measure"], configs, overrides
    )

    data_dir = Path(data_node or "data")
    exp_dir = Path("exp") / Path(training_file).stem
    assert Path(stages["create_dataset"].data_dir) == data_dir
    assert Path(stages["collect_stats"].stats_dir) == Path("exp/stats")
    assert Path(stages["train"].data_dir) == data_dir
    assert Path(stages["train"].exp_dir) == exp_dir
    assert Path(stages["infer"].inference_dir) == exp_dir / "inference"
    assert Path(stages["measure"].metrics_dir) == exp_dir / "inference" / "metrics"
    if recipe == "mini_an4":
        train_args = stages["train"].dataset.train[0].data_src_args
        infer_args = stages["infer"].dataset.test[0].data_src_args
        assert Path(stages["create_dataset"].create_dataset.data_path) == data_dir
        assert Path(train_args.data_path) == data_dir
        assert Path(infer_args.data_path) == data_dir


class ASRConfigCase:
    """Materialize role configs and observe resolved stage instances."""

    def __init__(self, root: Path):
        self.root = root
        self.configs = {
            path.stem: OmegaConf.create(
                path.read_text(encoding="utf-8").replace("__ROOT__", str(root))
            )
            for path in (_FIXTURES / "conf").glob("*.yaml")
        }
        self.calls: list[str] = []
        self.observed: dict[str, dict] = {}
        self.aliases: dict[str, dict[str, dict]] = {}

    def resolve(self, stage: str, configs=None, overrides=None):
        selected = self.configs if configs is None else configs
        return resolve_stage_configs(
            ASRSystem,
            [stage],
            selected,
            overrides or {},
        )[
            0
        ][stage]

    def stage_directory(self, stage: str) -> Path:
        config = self.resolve(stage)
        key = _CASES[stage]["directory_key"]
        return Path(OmegaConf.select(config, key))

    def directory_overrides(self) -> dict[str, str]:
        return {
            stage_info["directory_key"]: str(self.stage_directory(stage))
            for stage, stage_info in _CASES.items()
        }

    def execute(self, stages, *, overrides=None, configs=None):
        selected = self.configs if configs is None else configs
        conf_dir = self.root / "input_configs"
        conf_dir.mkdir(parents=True, exist_ok=True)
        args = ["--stages", *stages]
        for role, config in selected.items():
            path = conf_dir / f"{role}.yaml"
            OmegaConf.save(config, path)
            args += [f"--{role}_config", str(path)]
        for key, value in (overrides or {}).items():
            flag = "--" + key.replace(".", "-").replace("_", "-")
            args += [flag, str(value)]
        launch(ASRSystem, argv=args)


@pytest.fixture(name="case")
def create_case(tmp_path, monkeypatch):
    """Use real launch/resolution/persistence but mock expensive stage bodies."""
    case = ASRConfigCase(tmp_path)
    monkeypatch.setattr(
        "espnet3.systems.launch.load_and_merge_config",
        lambda path, **kwargs: OmegaConf.load(path),
    )
    monkeypatch.setattr(
        "espnet3.systems.launch.configure_logging",
        lambda: logging.getLogger("test.stage_matrix"),
    )

    for stage in _STAGES:

        def record(system, stage=stage):
            case.calls.append(stage)
            config = system.stage_configs[stage]
            case.observed[stage] = OmegaConf.to_container(config, resolve=True)
            spec = stage_spec(ASRSystem, stage)
            case.aliases[stage] = {
                role: OmegaConf.to_container(
                    getattr(system, f"{role}_config"),
                    resolve=True,
                )
                for role in resolve_config_roles(spec.config)
            }

        monkeypatch.setattr(ASRSystem, stage, record)

    return case


def test_matrix_covers_every_asr_stage():
    assert _STAGES == [spec.name for spec in ASRSystem.stages]


@pytest.mark.parametrize("stage", _STAGES)
def test_directory_resolves_from_role_configs(case, stage):
    config = case.resolve(stage)
    key = _CASES[stage]["directory_key"]

    assert OmegaConf.select(config, key) == str(case.stage_directory(stage))


@pytest.mark.parametrize("stage", _STAGES)
def test_cli_directory_override_reaches_stage_alias_and_snapshot(case, stage):
    key = _CASES[stage]["directory_key"]
    target = case.root / "selected" / stage

    case.execute([stage], overrides={key: target})

    assert case.calls == [stage]
    observed = OmegaConf.create(case.observed[stage])
    assert OmegaConf.select(observed, key) == str(target)
    for alias in case.aliases[stage].values():
        assert OmegaConf.select(OmegaConf.create(alias), key) == str(target)
    assert (target / f"{stage}.yaml").is_file()
    assert (target / f"{stage}.done").is_file()


@pytest.mark.parametrize("stage", _STAGES)
def test_saved_stage_directory_resolves_without_role_configs(case, stage):
    case.execute([stage])
    directory = case.stage_directory(stage)
    key = _CASES[stage]["directory_key"]

    replay = resolve_stage_configs(
        ASRSystem,
        [stage],
        {},
        {key: str(directory)},
    )[
        0
    ][stage]

    assert OmegaConf.select(replay, key) == str(directory)


@pytest.mark.parametrize("stage", _STAGES)
def test_single_stage_persists_no_exp_dir_config_registry(case, stage):
    case.execute([stage])

    snapshots = [
        path
        for path in case.root.rglob("*.yaml")
        if path.name in {f"{name}.yaml" for name in _STAGES}
    ]
    assert {path.name for path in snapshots} == {f"{stage}.yaml"}
    assert not (case.root / "data" / "v1" / "exp" / "train_a" / "config").exists()


@pytest.mark.parametrize("stage", _STAGES)
def test_cli_directory_paths_are_saved_as_plain_yaml_strings(case, stage):
    key = _CASES[stage]["directory_key"]
    target = case.root / "portable paths" / stage

    case.execute([stage], overrides={key: target})

    saved = target / f"{stage}.yaml"
    text = saved.read_text(encoding="utf-8")
    assert "!!python" not in text
    value = OmegaConf.select(OmegaConf.load(saved), key)
    assert isinstance(value, str)
    assert value == str(target)


@pytest.mark.parametrize(
    "stages",
    [
        ["create_dataset", "train_tokenizer", "collect_stats", "train"],
        ["train", "infer"],
        ["infer", "measure"],
        ["pack_model", "upload_model"],
        ["pack_demo", "upload_demo"],
        _STAGES,
    ],
)
def test_stage_sequences_persist_each_requested_node_in_declared_order(case, stages):
    case.execute(stages)

    assert case.calls == stages
    for stage in stages:
        directory = case.stage_directory(stage)
        assert (directory / f"{stage}.yaml").is_file()
        assert (directory / f"{stage}.done").is_file()


def test_completed_data_node_can_be_reused_by_requesting_train_only(case):
    case.execute(["create_dataset"])
    case.calls.clear()

    case.execute(["train"])

    assert case.calls == ["train"]
    assert (case.stage_directory("create_dataset") / "create_dataset.done").is_file()
    assert (case.stage_directory("train") / "train.done").is_file()


def test_standalone_inference_does_not_require_training_config(case):
    inference = OmegaConf.create(
        OmegaConf.to_container(case.configs["inference"], resolve=False)
    )

    case.execute(["infer"], configs={"inference": inference})

    assert case.calls == ["infer"]
    assert (Path(inference.inference_dir) / "infer.yaml").is_file()


def test_reusing_data_node_does_not_contaminate_new_training_variant(case):
    training_a = case.configs["training"]
    case.execute(["create_dataset"], configs={"training": training_a})

    training_b = OmegaConf.create(OmegaConf.to_container(training_a, resolve=False))
    training_b.exp_tag = "train_b"
    training_b.exp_dir = f"{training_b.recipe_dir}/exp/train_b"
    training_b.model = {"training_marker": "train_b"}
    training_b.optim = {"lr": 0.002}
    del training_b["training_only_a"]

    resolved = resolve_stage_configs(
        ASRSystem,
        ["train"],
        {"training": training_b},
        {"data_dir": str(training_b.data_dir)},
    )[0]["train"]

    assert resolved.exp_dir.endswith("/exp/train_b")
    assert resolved.model.training_marker == "train_b"
    assert resolved.optim.lr == 0.002
    assert "training_only_a" not in resolved
