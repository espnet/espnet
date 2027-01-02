"""The knnvc TEMPLATE: launcher stages and the shared default configs."""

from hydra.utils import instantiate
from omegaconf import OmegaConf

from espnet3.contract.stages import stage_names
from espnet3.systems.knnvc.system import KNNVCSystem
from espnet3.systems.launch import build_parser, default_conf_package
from espnet3.utils.config_utils import load_default_config

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_launcher_exposes_the_declared_stages   | --stages offers the system's |
# |                          | stages and one --<role>_config per config role. |
# | test_default_configs_resolve_from_the_template | launch() finds the        |
# |                          | TEMPLATE package from the system module.        |
# | test_load_default_config_train_contains_expected_defaults |              |
# | test_load_default_config_infer_declares_the_contract | model, input_key, |
# |                          | idx_key, contract and runner; no output_fn.     |
# | test_load_default_config_metrics_reads_the_transcript_from_the_data |    |


def test_launcher_exposes_the_declared_stages() -> None:
    parser = build_parser(KNNVCSystem)
    names = stage_names(KNNVCSystem)
    assert names.index("prepare_features") < names.index("train")
    assert "collect_stats" not in names and "train_tokenizer" not in names
    # VC ships no demo UI, so the demo stages stay out of the stage list.
    assert names[-2:] == ["pack_model", "upload_model"]

    args = parser.parse_args(["--stages", "prepare_features", "infer"])
    assert args.stages == ["prepare_features", "infer"]
    roles = {
        action.dest for action in parser._actions if action.dest.endswith("_config")
    }
    assert roles == {
        "training_config",
        "inference_config",
        "metrics_config",
        "publication_config",
    }


def test_default_configs_resolve_from_the_template() -> None:
    assert default_conf_package(KNNVCSystem) == "egs3.TEMPLATE.knnvc"
    for name in ("training", "inference", "metrics", "publication"):
        assert load_default_config(f"{name}.yaml", "egs3.TEMPLATE.knnvc") is not None


def test_load_default_config_train_contains_expected_defaults() -> None:
    cfg = load_default_config("training.yaml", "egs3.TEMPLATE.knnvc")
    assert (
        cfg.dataset._target_ == "espnet3.components.data.data_organizer.DataOrganizer"
    )
    assert cfg.prepare_features.prematch is True
    assert cfg.prepare_features.topk == 4
    assert cfg.dataloader.train.iter_factory is None
    assert cfg.best_model_criterion[0][0] == "valid/mel_loss"


def test_load_default_config_infer_declares_the_contract() -> None:
    cfg = load_default_config("inference.yaml", "egs3.TEMPLATE.knnvc")
    assert cfg.model._target_ == "espnet3.systems.knnvc.src.model.KNNVCModel"
    assert list(cfg.input_key) == ["speech", "reference_speech", "target_speaker"]
    assert cfg.idx_key == "pair_id"
    assert cfg.batch_size is None
    assert "output_fn" not in cfg and "output_artifacts" not in cfg
    assert not cfg.contract.get("imports")
    assert list(cfg.contract.inputs) == list(cfg.input_key)
    assert cfg.contract.inputs.speech.kind == "audio"
    assert cfg.contract.inputs.speech.sample_rate == 16000
    assert cfg.contract.inputs.speech.channels == 1
    assert cfg.contract.inputs.reference_speech.kind == "reference_audio"
    assert cfg.contract.inputs.reference_speech.channels == 1
    assert cfg.contract.inputs.target_speaker.kind == "text"
    assert list(cfg.contract.outputs) == ["wav"]
    assert cfg.contract.outputs.wav.kind == "audio"
    assert cfg.contract.outputs.wav.sample_rate == 16000
    assert (
        cfg.runner._target_
        == "espnet3.systems.knnvc.src.inference_runner.KNNVCInferenceRunner"
    )
    assert (
        cfg.provider._target_
        == "espnet3.systems.base.inference_provider.InferenceProvider"
    )


def test_load_default_config_metrics_scores_wer_utmos_and_speaker_with_versa() -> None:
    cfg = load_default_config("metrics.yaml", "egs3.TEMPLATE.knnvc")
    entry, eer = cfg.metrics
    assert eer.metric._target_.endswith("speaker_eer.SpeakerEER")
    assert dict(eer.inputs) == {
        "wav": "wav",
        "enroll": "dataset:target_reference",
        "probe": "dataset:target_probe",
    }
    assert cfg.dataset_artifacts.target_probe.type == "wav"
    assert entry.metric._target_ == "espnet3.components.metrics.versa.VersaMetric"
    names = [score.name for score in entry.metric.score_config]
    assert names == ["whisper_wer", "speaker", "pseudo_mos"]
    assert entry.metric.score_config[0].model_tag == "base"
    assert entry.metric.score_config[2].predictor_types == ["utmos"]
    assert list(entry.metric.outputs) == [
        "whisper_wer",
        "whisper_cer",
        "utmos",
        "spk_similarity",
    ]
    # An audio column must be written as WAV for VERSA to read it.
    assert cfg.dataset_artifacts.target_reference.type == "wav"
    # The transcript and the target speaker's utterance come from the data.
    assert dict(entry.inputs) == {
        "wav": "wav",
        "ref": "dataset:target_reference",
        "text": "dataset:text",
    }


def test_metrics_config_builds_a_metric_with_the_declared_contract() -> None:
    cfg = load_default_config("metrics.yaml", "egs3.TEMPLATE.knnvc")
    metric = instantiate(cfg.metrics[0].metric)
    assert [f.name for f in metric.inputs] == ["wav", "ref", "text"]
    assert [f.kind for f in metric.inputs] == ["audio", "audio", "text"]
    assert [f.name for f in metric.outputs] == [
        "whisper_wer",
        "whisper_cer",
        "utmos",
        "spk_similarity",
    ]


def test_template_configs_carry_the_official_vocoder_settings() -> None:
    """The vocoder's defaults live in the configs, not in Python."""
    train = load_default_config("training.yaml", "egs3.TEMPLATE.knnvc").model
    infer = load_default_config("inference.yaml", "egs3.TEMPLATE.knnvc").model
    assert train._target_.endswith("vocoder.KNNVCVocoderModel")
    assert train.generator.in_channels == 1024
    assert list(train.generator.upsample_scales) == [10, 8, 2, 2]
    assert train.mel.hop_length == 320 and train.mel.n_mels == 80
    assert (train.lambda_adv, train.lambda_feat_match, train.lambda_mel) == (
        1.0,
        2.0,
        45.0,
    )
    assert train.official_period_output_kernel is True
    # Inference must rebuild the network training used.
    assert OmegaConf.to_container(infer.generator) == OmegaConf.to_container(
        train.generator
    )
