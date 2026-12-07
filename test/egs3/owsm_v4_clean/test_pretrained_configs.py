"""The pretrained-checkpoint configs must track the recipe's own."""

from pathlib import Path

from omegaconf import OmegaConf

CONF = Path(__file__).parents[3] / "egs3" / "owsm_v4_clean" / "esp2_s2t" / "conf"


def _load(name):
    return OmegaConf.to_container(OmegaConf.load(CONF / name))


def test_inference_differs_only_in_checkpoint_and_test_sets():
    ours, pretrained = _load("inference.yaml"), _load("inference_pretrained.yaml")
    for key in ("dataset", "batch_size"):
        ours.pop(key), pretrained.pop(key)
    ours.pop("cache")
    checkpoint = ours["model"].pop("model")
    checkpoint.pop("_target_"), checkpoint.pop("s2t_train_config")
    checkpoint.pop("s2t_model_file")
    assert pretrained["model"].pop("model_tag") == "espnet/owsm_v4_medium_1B"
    assert pretrained["model"].pop("model") == checkpoint
    assert pretrained == ours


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
