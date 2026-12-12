"""Tests for the esp2_enh VERSA metrics configuration."""

from pathlib import Path

import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

from espnet3.components.metrics.versa import VersaMetric

REPO_ROOT = Path(__file__).resolve().parents[5]
TEMPLATE_METRICS_CONFIG = REPO_ROOT / "egs3/TEMPLATE/esp2_enh/conf/metrics.yaml"
RECIPE_METRICS_CONFIGS = [
    REPO_ROOT / "egs3/mini_an4/esp2_enh/conf/metrics.yaml",
    REPO_ROOT / "egs3/vctk_noisy/esp2_enh/conf/metrics.yaml",
]


def _load_merged_metrics_config(recipe_config: Path | None = None):
    template = OmegaConf.load(TEMPLATE_METRICS_CONFIG)
    if recipe_config is None:
        return template
    override = OmegaConf.load(recipe_config)
    if override is None:
        return template
    return OmegaConf.merge(template, override)


@pytest.mark.parametrize(
    "recipe_config",
    [None, *RECIPE_METRICS_CONFIGS],
    ids=["template", "mini_an4", "vctk_noisy"],
)
def test_esp2_enh_metrics_config_uses_versa_metric(recipe_config):
    cfg = _load_merged_metrics_config(recipe_config)

    assert cfg.dataset_artifacts.speech_ref1.type == "wav"
    assert cfg.dataset_artifacts.speech_ref1.sample_rate == 16000
    assert len(cfg.metrics) == 1

    entry = cfg.metrics[0]
    assert OmegaConf.to_container(entry.inputs) == {
        "wav": "enhanced",
        "ref": "dataset:speech_ref1",
    }

    metric = instantiate(entry.metric)
    assert isinstance(metric, VersaMetric)
    assert [item["name"] for item in metric.score_config] == [
        "signal_metric",
        "pesq",
        "stoi",
    ]
    assert [field.name for field in metric.outputs] == ["si_snr", "pesq", "stoi"]
    assert [field.name for field in metric.inputs] == ["wav", "ref"]
    assert metric.use_gpu is False


def test_esp2_enh_versa_metric_rejects_missing_input(tmp_path):
    cfg = _load_merged_metrics_config()
    metric = instantiate(cfg.metrics[0].metric)

    with pytest.raises(KeyError, match="requires 'ref' input"):
        metric({"wav": tmp_path / "enhanced.scp"}, test_name="test")
