"""Tests for the targets an untrusted model bundle may build."""

from pathlib import Path

import pytest
import yaml
from hydra.utils import get_object

from espnet3.utils.untrusted_targets import (
    UNTRUSTED_ALLOWED_TARGETS,
    UntrustedTargetError,
    checked_instantiate,
    checked_task_class,
    disallowed_targets,
    untrusted_load,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("target", sorted(UNTRUSTED_ALLOWED_TARGETS))
def test_allowed_target_resolves_to_the_listed_class(target):
    """Every entry names a class under its own qualified name."""
    obj = get_object(target)
    assert isinstance(obj, type)
    assert f"{obj.__module__}.{obj.__qualname__}" == target


def _recipe_inference_targets():
    targets = set()
    for path in sorted((REPO_ROOT / "egs3").glob("**/conf/*infer*.yaml")):
        stack = [yaml.safe_load(path.read_text(encoding="utf-8"))]
        while stack:
            value = stack.pop()
            if isinstance(value, dict):
                target = value.get("_target_")
                # Recipe-local code under src/ needs trust_user_code anyway.
                if isinstance(target, str) and not target.startswith("src."):
                    targets.add(target)
                stack.extend(value.values())
            elif isinstance(value, list):
                stack.extend(value)
    return sorted(targets)


def test_recipe_inference_targets_are_allowed():
    """The inference configs of egs3 recipes load without trust_user_code."""
    targets = _recipe_inference_targets()
    assert targets, "no egs3 inference configs found"
    assert disallowed_targets({"targets": [{"_target_": t} for t in targets]}) == []


def test_disallowed_targets_reports_nested_and_aliased_targets():
    config = {
        "model": {
            "_target_": "espnet2.bin.asr_inference.Speech2Text",
            "nested": {"_target_": "pathlib.Path"},
        },
        "alias": {"_target_": "espnet3.systems.base.inference_provider.os.system"},
    }
    assert disallowed_targets(config) == [
        "espnet3.systems.base.inference_provider.os.system",
        "pathlib.Path",
    ]


def test_checked_instantiate_refuses_only_inside_untrusted_load(tmp_path):
    probe = tmp_path / "target_ran"
    config = {"_target_": "os.makedirs", "name": str(probe)}
    with untrusted_load():
        with pytest.raises(UntrustedTargetError, match="os.makedirs"):
            checked_instantiate(config, source="test config")
    assert not probe.exists()

    checked_instantiate(config, source="test config")
    assert probe.is_dir()


def test_untrusted_load_resets_after_error():
    with pytest.raises(RuntimeError):
        with untrusted_load():
            raise RuntimeError
    checked_instantiate({"_target_": "builtins.dict"}, source="test config")


@pytest.mark.parametrize(
    "task_path",
    [
        "os.system",
        "espnet2.tasks.abs_task.os.system",
        "espnet2.train.abs_espnet_model.AbsESPnetModel",
    ],
)
def test_checked_task_class_refuses_non_task_inside_untrusted_load(task_path):
    with untrusted_load():
        with pytest.raises(UntrustedTargetError):
            checked_task_class(task_path)


def test_checked_task_class_allows_espnet_task_inside_untrusted_load():
    with untrusted_load():
        task = checked_task_class("espnet2.tasks.gan_codec.GANCodecTask")
    assert task.__name__ == "GANCodecTask"
