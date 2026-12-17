"""Tests for egs3/TEMPLATE/esp2_s2t.

A recipe runs through ``launch(ESP2S2TSystem)``, which merges the recipe's
configs over this package's conf/. These tests check the package name and the
default configs in it.
"""

import pytest

# These imports are at module level. The first one imports torch and lightning,
# which takes longer than the per-test timeout allows.
from espnet3.systems.esp2_s2t.system import ESP2S2TSystem  # noqa: E402
from espnet3.systems.launch import build_parser, default_conf_package
from espnet3.utils.config_utils import load_default_config

PACKAGE = "egs3.TEMPLATE.esp2_s2t"


def test_a_recipe_merges_over_this_template_not_the_asr_one():
    """launch() reads the defaults for ESP2S2TSystem from egs3.TEMPLATE.esp2_s2t.

    The package name comes from the system's module name. If launch() used the ASR
    template's defaults, no error would be raised. The configs would still load,
    and the recipe would get a tokenizer block from another system.
    """
    assert default_conf_package(ESP2S2TSystem) == PACKAGE


def test_train_tokenizer_is_a_stage_this_system_offers():
    """ESP2S2TSystem declares train_tokenizer, so --stages accepts it.

    The stage does nothing when the training config has no tokenizer block, as
    in a recipe whose vocabulary comes with the checkpoint.
    """
    assert "train_tokenizer" in [s.name for s in ESP2S2TSystem.stages]
    args = build_parser(ESP2S2TSystem).parse_args(["--stages", "train_tokenizer"])
    assert args.stages == ["train_tokenizer"]


@pytest.mark.parametrize(
    "config_name",
    [
        "training.yaml",
        "inference.yaml",
        "metrics.yaml",
        "publication.yaml",
        "demo.yaml",
    ],
)
def test_every_config_a_recipe_can_pass_has_a_default_here(config_name):
    """The template has a default for each config that a recipe can pass.

    launch() merges each of these configs over its default.
    """
    assert load_default_config(config_name, PACKAGE) is not None


def test_the_training_default_names_the_s2t_task_and_no_tokenizer():
    """The training default sets the S2T task and has no tokenizer block.

    These are the two places where this template differs from a generic one.
    """
    cfg = load_default_config("training.yaml", PACKAGE)
    assert cfg.task == "espnet3.systems.esp2_s2t.task.S2TTask"
    assert "tokenizer" not in cfg
    # The create_dataset stage prefers a recipe's DatasetBuilder, so the hook is
    # empty. It does not point to a module that a recipe does not have. The stage
    # reads the hook as dict(getattr(config, "create_dataset", {})), and that
    # default is used only when the key is absent. So a null hook would be passed
    # to dict(), which raises before any builder method runs.
    assert dict(cfg.create_dataset) == {}


def test_the_training_default_carries_the_dataloader_plumbing():
    """The training default has the dataloader settings that recipes do not set.

    A recipe's dataloader block is a partial overlay on this one. Recipes override
    only the batch settings, so the iterator target and the collate function must
    be set here. There are no sharding keys: sharding is a dataset attribute, and
    with `iter_factory: null` every key here goes to torch's DataLoader.
    """
    cfg = load_default_config("training.yaml", PACKAGE)
    assert (
        cfg.dataset._target_ == "espnet3.components.data.data_organizer.DataOrganizer"
    )
    assert (
        cfg.dataloader.collate_fn._target_ == "espnet2.train.collate_fn.CommonCollateFn"
    )
    assert (
        cfg.dataloader.train.iter_factory._target_
        == "espnet2.iterators.sequence_iter_factory.SequenceIterFactory"
    )
    for mode in ("train", "valid"):
        assert "total_shards" not in cfg.dataloader[mode]
        assert "dist_world_size" not in cfg.dataloader[mode]


def test_the_metric_default_is_the_wer_of_the_hypothesis():
    """The metric default is a plain WER, which needs no SOT setting.

    SOT recipes replace the list with the utterance-group metrics.
    """
    cfg = load_default_config("metrics.yaml", PACKAGE)
    targets = [entry.metric._target_ for entry in cfg.metrics]
    assert targets == ["espnet3.systems.esp2_asr.metrics.wer.WER"]
    assert dict(cfg.metrics[0].inputs) == {"ref": "dataset:text", "hyp": "hyp"}


def test_the_inference_default_is_the_espnet2_speech2text_and_runner():
    """The inference default uses espnet2's S2T Speech2Text and the plain runner.

    SOT recipes set the SOT Speech2Text and SotInferenceRunner themselves.
    """
    cfg = load_default_config("inference.yaml", PACKAGE)
    assert cfg.model._target_ == "espnet2.bin.s2t_inference.Speech2Text"
    assert cfg.runner._target_ == (
        "espnet3.systems.esp2_s2t.src.inference_runner.ESP2S2TInferenceRunner"
    )
    assert cfg.input_key == "speech"
    assert cfg.batch_size is None
    assert list(cfg.contract.outputs) == ["hyp"]
    assert "output_fn" not in cfg
