"""Tests that the recipe configs override the VC TEMPLATE defaults correctly."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from espnet3.utils.config_utils import load_and_merge_config

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_recipe_training_config_merges_over_template | Model, GAN optimizers,  |
# |                          | encoder and the official split survive the merge.|
# | test_recipe_publication_config_keeps_features_out_of_the_bundle |          |
# |                          | The published checkpoint is one pack_model keeps. |
# | test_recipe_metrics_config_scores_wer_utmos_and_speaker |                     |
# |                          | measure has a real metric reading wav + text.   |
# | test_recipe_inference_configs_inherit_the_contract |                    |
# |                          | model target, input_key, idx_key, contract and  |
# |                          | runner come from the TEMPLATE; no output_fn.    |
# | test_pretrained_inference_config_uses_a_released_generator |               |
# |                          | inference_pretrained.yaml points at one of the    |
# |                          | authors' two released generators, not a `do_` state.|

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_child_config(path: Path, default: str) -> DictConfig:
    """Load a config together with the paths it inherits from earlier stages."""
    cfg = load_and_merge_config(
        path, default, default_package="egs3.TEMPLATE.knnvc", resolve=False
    )
    inherited = {
        "recipe_dir": ".",
        "data_dir": "./data",
        "exp_tag": "training",
        "exp_dir": "./exp/training",
        "inference_dir": "./exp/training/inference",
    }
    cfg = OmegaConf.merge(inherited, cfg)
    OmegaConf.resolve(cfg)
    return cfg


def test_recipe_training_config_merges_over_template(tmp_path: Path) -> None:
    recipe_config = _REPO_ROOT / "egs3/librispeech_100/knnvc/conf/training.yaml"
    cfg = load_and_merge_config(
        recipe_config, "training.yaml", default_package="egs3.TEMPLATE.knnvc"
    )
    assert cfg.model._target_ == "espnet3.systems.knnvc.src.vocoder.KNNVCVocoderModel"
    assert set(cfg.optimizers) == {"generator", "discriminator"}
    assert set(cfg.schedulers) == {"generator", "discriminator"}
    assert cfg.optimizers.generator.params == "generator"
    assert (
        cfg.prepare_features.encoder._target_
        == "espnet3.systems.knnvc.src.wavlm_encoder.WavLMEncoder"
    )
    assert cfg.prepare_features.encoder.layer == 6
    # The vocoder datasets read from the prepare_features output directory.
    train_args = cfg.dataset.train[0].data_src_args
    assert train_args.features_dir == cfg.prepare_features.features_dir
    assert train_args.kind == "vocoder" and train_args.split == "train-clean-100"
    valid_args = cfg.dataset.valid[0].data_src_args
    assert valid_args.split == "dev-clean" and valid_args.segment_frames is None
    # Both splits must get features, as in the official prematch script.
    assert [d.name for d in cfg.prepare_features.dataset] == [
        "train-clean-100",
        "dev-clean",
    ]


def test_recipe_publication_config_keeps_features_out_of_the_bundle() -> None:
    cfg = _load_child_config(
        _REPO_ROOT / "egs3/librispeech_100/knnvc/conf/publication.yaml",
        "publication.yaml",
    )
    excludes = list(cfg.pack_model.exclude)
    assert "wavlm_l*_prematched" in excludes
    assert "last.ckpt" in excludes
    assert cfg.pack_model.readme.endswith("hf_model_readme.md")
    # The published checkpoint must be one the bundle actually contains.
    inference = _load_child_config(
        _REPO_ROOT / "egs3/librispeech_100/knnvc/conf/inference.yaml", "inference.yaml"
    )
    checkpoint = inference.model.vocoder_checkpoint
    assert checkpoint.endswith(".pth")
    assert not any(Path(checkpoint).name == pattern for pattern in excludes)


def test_pretrained_inference_config_uses_a_released_generator() -> None:
    """The no-training config points at a released *generator*.

    The kNN-VC v0.1 release ships two generators (`prematch_g_02500000.pt`,
    trained on prematched features, and `g_02500000.pt`, trained on plain WavLM
    features) plus two `*_do_*.pt` discriminator/optimizer states that cannot be
    used for inference. Only the generators are valid here.
    """
    cfg = _load_child_config(
        _REPO_ROOT / "egs3/librispeech_100/knnvc/conf/inference_pretrained.yaml",
        "inference.yaml",
    )
    checkpoint = cfg.model.vocoder_checkpoint
    assert checkpoint.startswith(
        "https://github.com/bshall/knn-vc/releases/download/v0.1/"
    )
    assert Path(checkpoint).name in ("prematch_g_02500000.pt", "g_02500000.pt")
    assert "_do_" not in Path(checkpoint).name


def test_recipe_metrics_config_scores_wer_and_utmos() -> None:
    """``measure`` must have a metric to run, reading what ``infer`` writes."""
    cfg = _load_child_config(
        _REPO_ROOT / "egs3/librispeech_100/knnvc/conf/metrics.yaml", "metrics.yaml"
    )
    assert cfg.metrics, "the recipe ships no metric, so measure cannot run"
    entry = cfg.metrics[0]
    assert entry.metric._target_.endswith("versa.VersaMetric")
    assert "whisper_wer" in [score.name for score in entry.metric.score_config]
    assert list(entry.metric.outputs) == [
        "whisper_wer",
        "whisper_cer",
        "utmos",
        "spk_similarity",
    ]
    # The converted audio comes from infer, the transcript and the target
    # speaker's utterance from the data.
    assert entry.inputs.wav == "wav" and entry.inputs.text == "dataset:text"
    assert entry.inputs.ref == "dataset:target_reference"


def test_recipe_source_baseline_has_its_own_inference_config() -> None:
    """Its scores go where its inference config says, not over a vocoder's."""
    cfg = _load_child_config(
        _REPO_ROOT / "egs3/librispeech_100/knnvc/conf/inference_source.yaml",
        "inference.yaml",
    )
    (test,) = cfg.dataset.test
    assert test.name == "test-clean" and test.data_src_args.kind == "conversion"
    assert test.data_src_args.num_pairs == 200 and test.data_src_args.seed == 1234


def test_recipe_source_baseline_scores_the_unconverted_source() -> None:
    """The baseline reads the source audio, so it needs no converted output."""
    cfg = _load_child_config(
        _REPO_ROOT / "egs3/librispeech_100/knnvc/conf/metrics_source_baseline.yaml",
        "metrics.yaml",
    )
    entry, eer = cfg.metrics
    assert dict(eer.inputs) == {
        "wav": "dataset:speech",
        "enroll": "dataset:target_reference",
        "probe": "dataset:target_probe",
    }
    assert dict(entry.inputs) == {
        "wav": "dataset:speech",
        "ref": "dataset:target_reference",
        "text": "dataset:text",
    }
    assert list(entry.metric.outputs) == [
        "whisper_wer",
        "whisper_cer",
        "utmos",
        "spk_similarity",
    ]
    assert {k: v.type for k, v in cfg.dataset_artifacts.items()} == {
        "speech": "wav",
        "target_reference": "wav",
        "target_probe": "wav",
    }


def test_recipe_inference_configs_inherit_the_contract() -> None:
    """Both inference overlays only add the vocoder; the boundary is shared."""
    for name in ("inference.yaml", "inference_pretrained.yaml"):
        cfg = _load_child_config(
            _REPO_ROOT / "egs3/librispeech_100/knnvc/conf" / name, "inference.yaml"
        )
        assert cfg.model._target_ == "espnet3.systems.knnvc.src.model.KNNVCModel"
        assert cfg.model.vocoder_checkpoint
        assert list(cfg.input_key) == ["speech", "reference_speech", "target_speaker"]
        assert list(cfg.contract.inputs) == list(cfg.input_key)
        assert cfg.idx_key == "pair_id"
        assert cfg.batch_size is None
        assert "output_fn" not in cfg
        assert cfg.contract.inputs.reference_speech.kind == "reference_audio"
        assert not cfg.contract.get("imports")
        assert list(cfg.contract.outputs) == ["wav"]
        assert cfg.runner._target_.endswith("inference_runner.KNNVCInferenceRunner")
        assert cfg.dataset.test[0].data_src_args.kind == "conversion"
