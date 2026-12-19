"""Tests for the egs3/TEMPLATE/esp2_gan_svs configs and the ACE-Opencpop overlays."""

from pathlib import Path

from hydra.utils import get_class, instantiate

from espnet3.contract.inference import load_inference_contract
from espnet3.systems.esp2_gan_svs.system import ESP2GANSVSSystem
from espnet3.systems.launch import build_parser, default_conf_package
from espnet3.utils.config_utils import load_and_merge_config, load_default_config

PACKAGE = "egs3.TEMPLATE.esp2_gan_svs"
RECIPE_CONF = Path(__file__).resolve().parents[4] / "egs3/acesinger/esp2_gan_svs/conf"


def test_the_system_reads_this_template_and_takes_four_roles() -> None:
    assert default_conf_package(ESP2GANSVSSystem) == PACKAGE
    args = build_parser(ESP2GANSVSSystem).parse_args(["--stages", "train"])
    for role in ("training", "inference", "metrics", "publication"):
        assert getattr(args, f"{role}_config") is None
    assert not hasattr(args, "demo_config")


def test_training_defaults_use_the_system_task_and_preprocessor() -> None:
    config = load_default_config("training.yaml", PACKAGE)
    assert get_class(config.task).__name__ == "GANSVSTask"
    assert config.task.startswith("espnet3.systems.esp2_gan_svs.")
    preprocessor = get_class(config.dataset.preprocessor._target_)
    assert preprocessor.__module__ == "espnet3.systems.esp2_gan_svs.src.preprocessor"
    assert set(config.optimizers) == {"generator", "discriminator"}
    assert config.trainer.gan.generator_first is False


def test_inference_defaults_wire_singing_generate_to_the_svs_runner() -> None:
    config = load_default_config("inference.yaml", PACKAGE)
    assert config.model._target_ == "espnet2.bin.svs_inference.SingingGenerate"
    assert config.batch_size is None
    assert get_class(config.runner._target_).__name__ == "SVSInferenceRunner"
    contract = load_inference_contract(config.contract)
    contract.validate_input_keys(list(config.input_key))
    kinds = {field.name: field.kind for field in contract.inputs}
    assert kinds == {"label": "svs_label", "score": "svs_score", "sids": "number"}
    (wav,) = contract.outputs
    assert (wav.kind, wav.channels, wav.options["sample_rate"]) == ("audio", 1, 44100)


def test_metric_inputs_match_the_declared_metric_inputs() -> None:
    for config in (
        load_default_config("metrics.yaml", PACKAGE),
        load_and_merge_config(
            RECIPE_CONF / "metrics.yaml", "metrics.yaml", PACKAGE, resolve=False
        ),
    ):
        (entry,) = config.metrics
        metric = instantiate(entry.metric)
        assert type(metric).__name__ == "ShardedVersaMetric"
        assert set(entry.inputs) == {field.name for field in metric.inputs}
        assert entry.inputs.ref == "dataset:singing"
        assert config.dataset_artifacts.singing.sample_rate == 44100
        assert [f.name for f in metric.outputs] == [
            "mcd",
            "f0rmse",
            "f0corr",
            "singmos",
        ]


def test_recipe_overlays_keep_the_template_wiring() -> None:
    training = load_and_merge_config(
        RECIPE_CONF / "tuning/training_visinger2.yaml",
        "training.yaml",
        PACKAGE,
        resolve=False,
    )
    assert training.task == "espnet3.systems.esp2_gan_svs.task.GANSVSTask"
    assert training.dataset.preprocessor._target_.endswith("SVSPreprocessor")
    assert training.dataset.preprocessor.fs == 44100
    assert training.trainer.gan.generator_first is True
    assert "generator_first" not in training

    inference = load_and_merge_config(
        RECIPE_CONF / "inference.yaml", "inference.yaml", PACKAGE, resolve=False
    )
    assert "output_fn" not in inference
    assert inference.model._target_ == "espnet2.bin.svs_inference.SingingGenerate"
    assert inference.model.noise_scale == 0.667
    assert inference.runner._target_.endswith("SVSInferenceRunner")
    assert inference.dataset.test[0].data_src_args.inference is True
