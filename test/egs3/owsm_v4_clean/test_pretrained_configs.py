"""The pretrained-checkpoint configs must track the recipe's own."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

CONF = Path(__file__).parents[3] / "egs3" / "owsm_v4_clean" / "esp2_s2t" / "conf"

CHECKPOINTS = {
    "base": ("owsm_v4_base_102M", "base (102M)"),
    "small": ("owsm_v4_small_370M", "small (370M)"),
    "medium": ("owsm_v4_medium_1B", "medium (1B)"),
}


def _load(name):
    return OmegaConf.to_container(OmegaConf.load(CONF / name))


def _as_medium(text, size):
    tag, label = CHECKPOINTS[size]
    for old, new in (
        (tag, CHECKPOINTS["medium"][0]),
        (label, CHECKPOINTS["medium"][1]),
        (f"pretrained_{size}", "pretrained_medium"),
        (f"training_{size}", "training_medium"),
        (f"v4 {size} checkpoint", "v4 medium checkpoint"),
        (f"of a {size} model", "of a medium model"),
        (f"\n# {size} checkpoint.", "\n# medium checkpoint."),
    ):
        text = text.replace(old, new)
    return text


@pytest.mark.parametrize("size", sorted(CHECKPOINTS))
def test_inference_differs_only_in_checkpoint_and_test_sets(size):
    ours = _load("inference.yaml")
    pretrained = _load(f"inference_pretrained_{size}.yaml")
    for key in ("dataset", "batch_size"):
        ours.pop(key), pretrained.pop(key)
    ours.pop("cache")
    assert pretrained.pop("inference_dir") == "${exp_dir}/inference_pretrained"
    checkpoint = ours["model"].pop("model")
    checkpoint.pop("_target_"), checkpoint.pop("s2t_train_config")
    checkpoint.pop("s2t_model_file")
    tag = pretrained["model"].pop("model_tag")
    assert tag == f"espnet/{CHECKPOINTS[size][0]}"
    assert pretrained["model"].pop("model") == checkpoint
    assert pretrained == ours


@pytest.mark.parametrize("kind", ["inference", "publication"])
@pytest.mark.parametrize("size", ["base", "small"])
def test_sizes_differ_only_in_checkpoint(kind, size):
    text = (CONF / f"{kind}_pretrained_{size}.yaml").read_text()
    medium = (CONF / f"{kind}_pretrained_medium.yaml").read_text()
    assert CHECKPOINTS[size][0] in text
    assert _as_medium(text, size) == medium


def test_metrics_differ_only_in_cleaners_and_ter_tokenizer():
    ours, pretrained = _load("metrics.yaml"), _load("metrics_pretrained.yaml")
    bpemodel = pretrained["metrics"][2]["metric"].pop("bpemodel")
    ours["metrics"][2]["metric"].pop("bpemodel")
    for entry in pretrained["metrics"]:
        for side in ("ref_cleaner", "hyp_cleaner"):
            assert entry["metric"].pop(side) == ["whisper_en"]
    for entry in ours["metrics"]:
        for side in ("ref_cleaner", "hyp_cleaner"):
            entry["metric"].pop(side)
    assert pretrained == ours
    assert bpemodel["repo_id"] == "espnet/owsm_v4_medium_1B"
