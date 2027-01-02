"""Check the saved stage layout of every shipped ESPnet3 recipe."""

import runpy
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from espnet3.contract.stages import roles, stage_names, stage_spec
from espnet3.systems.launch import default_conf_package
from espnet3.utils.config_utils import load_and_merge_config, load_default_config
from espnet3.utils.stage_configs import resolve_stage_configs

_EGS3 = Path(__file__).resolve().parents[2] / "egs3"
_RECIPES = sorted(_EGS3.glob("*/*/run.py"))


def _load_recipe_configs(conf, role, package):
    default = f"{role}.yaml"
    path = conf / default
    variants = sorted(
        file
        for directory in (conf, conf / "tuning")
        for file in directory.glob(f"{role}*.yaml")
        if file != path
    )
    if path.is_file():
        variants.insert(0, path)
    if not variants:
        return [(f"template:{default}", load_default_config(default, package))]
    configs = [
        (
            str(file.relative_to(conf)),
            load_and_merge_config(file, default, package, resolve=False),
        )
        for file in variants
    ]
    # A top-level `???` marks a base file that another variant completes.
    return [
        (name, config)
        for name, config in configs
        if not any(OmegaConf.is_missing(config, key) for key in config)
    ]


def _check_paths(resolved, context):
    exp_dir = Path(resolved["train"].exp_dir) if "train" in resolved else None
    if "infer" in resolved and exp_dir is not None:
        assert Path(resolved["infer"].inference_dir).parent == exp_dir, context
    if "measure" in resolved and "infer" in resolved:
        assert Path(resolved["measure"].metrics_dir).parent == Path(
            resolved["infer"].inference_dir
        ), context
    if "pack_model" in resolved:
        pack = resolved["pack_model"].pack_model
        assert not Path(pack.meta_dir).is_relative_to(pack.out_dir), context
        if exp_dir is not None:
            assert Path(pack.out_dir).parent == exp_dir, context
            assert exp_dir in Path(pack.meta_dir).parents, context


@pytest.mark.execution_timeout(30.0)  # Some recipes ship many config variants.
@pytest.mark.parametrize(
    "entrypoint",
    _RECIPES,
    ids=[str(path.parent.relative_to(_EGS3)) for path in _RECIPES],
)
def test_recipe_uses_the_stage_tree(entrypoint, tmp_path, monkeypatch):
    """Resolve each config variant through the recipe's registered system."""
    calls = []

    def record_launch(system, *, conf_package=None):
        calls.append((system, conf_package or default_conf_package(system)))

    monkeypatch.setattr("espnet3.systems.launch.launch", record_launch)
    monkeypatch.chdir(tmp_path)
    # These recipes require a corpus path during config resolution.
    monkeypatch.setenv("URGENT25_ROOT", str(tmp_path / "urgent25"))
    monkeypatch.setenv("FISHER_CACHE", str(tmp_path / "fisher"))
    runpy.run_path(str(entrypoint), run_name="__main__")
    [(system, package)] = calls
    supported = set(stage_names(system))
    stage_dirs = {
        "create_dataset": "data_dir",
        "train": "exp_dir",
        "infer": "inference_dir",
        "measure": "metrics_dir",
        "pack_model": "pack_model.meta_dir",
        "upload_model": "pack_model.meta_dir",
    }
    for stage, key in stage_dirs.items():
        if stage in supported:
            assert stage_spec(system, stage).log_dir == key, stage

    known_roles = ("training", "inference", "metrics", "publication")
    conf = entrypoint.parent / "conf"
    variants = {
        role: _load_recipe_configs(conf, role, package)
        for role in known_roles
        if role in roles(system)
    }
    defaults = {role: options[0][1] for role, options in variants.items()}
    requested = [
        stage
        for stage in ("create_dataset", "train", "infer", "measure", "pack_model")
        if stage in supported
    ]
    if "train" in requested:
        training = OmegaConf.create(
            OmegaConf.to_container(defaults["training"], resolve=False)
        )
        training.exp_dir = str(tmp_path / "experiments" / "yaml-run")
        configured = {**defaults, "training": training}
        resolved, _, _ = resolve_stage_configs(system, requested, configured, {})
        assert resolved["train"].exp_dir == training.exp_dir
        _check_paths(resolved, "custom exp_dir in the training config")

        cli_exp_dir = str(tmp_path / "experiments" / "cli-run")
        resolved, _, _ = resolve_stage_configs(
            system, requested, configured, {"exp_dir": cli_exp_dir}
        )
        assert resolved["train"].exp_dir == cli_exp_dir
        _check_paths(resolved, "custom --exp-dir")

    data_path = str(tmp_path / "data" / "data_v1")
    for role, options in variants.items():
        for name, config in options:
            configs = {**defaults, role: config}
            resolved, _, _ = resolve_stage_configs(system, requested, configs, {})
            context = f"{role} {name}"
            _check_paths(resolved, context)
            if "create_dataset" in resolved and "train" in resolved:
                separate, _, _ = resolve_stage_configs(
                    system, requested, configs, {"data_dir": data_path}
                )
                exp_dir = Path(resolved["train"].exp_dir)
                assert separate["create_dataset"].data_dir == data_path, context
                assert separate["train"].data_dir == data_path, context
                assert Path(separate["train"].exp_dir) == exp_dir, context
                assert not exp_dir.is_relative_to(resolved["train"].data_dir), context
                _check_paths(separate, context)
