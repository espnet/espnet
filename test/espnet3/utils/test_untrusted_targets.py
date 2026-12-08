"""Tests for the targets an untrusted model bundle may build."""

from pathlib import Path

import pytest
import yaml
from hydra.utils import get_object

from espnet3.utils.untrusted_targets import (
    UNTRUSTED_ALLOWED_TARGETS,
    UNUSED_BY_INFERENCE_MODEL,
    UntrustedTargetError,
    check_targets,
    disallowed_targets,
    refused_components,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("target", sorted(UNTRUSTED_ALLOWED_TARGETS))
def test_allowed_target_resolves_to_the_listed_class(target):
    """Every entry names a class under its own qualified name."""
    obj = get_object(target)
    assert isinstance(obj, type)
    assert f"{obj.__module__}.{obj.__qualname__}" == target


def _espnet2_backend_recipe_configs():
    configs = []
    for path in sorted((REPO_ROOT / "egs3").glob("**/conf/*infer*.yaml")):
        config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        target = (config.get("model") or {}).get("_target_", "")
        if target.startswith("espnet2.bin."):
            configs.append(pytest.param(config, id=str(path.relative_to(REPO_ROOT))))
    return configs


@pytest.mark.parametrize("config", _espnet2_backend_recipe_configs())
def test_espnet2_backend_recipes_load_without_trust(config):
    """egs3 recipes with an ESPnet2 backend need no trust_user_code."""
    for key in UNUSED_BY_INFERENCE_MODEL:
        config.pop(key, None)
    assert disallowed_targets(config) == []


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


def test_check_targets_names_the_refused_target():
    with pytest.raises(UntrustedTargetError, match="os.makedirs"):
        check_targets({"_target_": "os.makedirs"}, "test config")


def test_refused_components_finds_nested_values_case_insensitively():
    config = {"frontend": "fused", "frontend_conf": {"frontends": [{"t": "S3PRL"}]}}
    assert refused_components(config) == ["S3PRL"]
    assert refused_components({"frontend": "default"}) == []
