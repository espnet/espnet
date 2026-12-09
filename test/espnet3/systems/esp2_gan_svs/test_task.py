"""Tests for the ESPnet3 GAN SVS task copy."""

import argparse
import copy
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from espnet2.gan_svs.espnet_model import ESPnetGANSVSModel
from espnet2.gan_svs.vits import VITS
from espnet2.layers.global_mvn import GlobalMVN
from espnet2.svs.feats_extract.score_feats_extract import SyllableScoreFeats
from espnet2.tasks.gan_svs import GANSVSTask as ESPnet2GANSVSTask
from espnet2.train.collate_fn import CommonCollateFn
from espnet2.train.preprocessor import SVSPreprocessor
from espnet2.tts.feats_extract.dio import Dio
from espnet2.tts.feats_extract.energy import Energy
from espnet2.tts.feats_extract.log_mel_fbank import LogMelFbank
from espnet2.tts.feats_extract.ying import Ying
from espnet3.systems.esp2_gan_svs.task import GANSVSTask

TOKENS = ["<blank>", "<unk>", "SP", "y", "v", "<sos/eos>"]

# The reduced VISinger 2 of the mini_an4 recipe, at 16 kHz with 80 mel bins.
MINI_AN4_MODEL = OmegaConf.to_container(
    OmegaConf.load(
        Path(__file__).resolve().parents[4]
        / "egs3/mini_an4/esp2_gan_svs/conf/training.yaml"
    ).model
)
MINI_AN4_KEYS = [
    "feats_extract",
    "feats_extract_conf",
    "score_feats_extract",
    "score_feats_extract_conf",
    "pitch_extract",
    "pitch_extract_conf",
    "svs",
    "svs_conf",
]


def _make_model_args(**overrides):
    """Return the parser defaults with the mini_an4 model, plus overrides."""
    args = GANSVSTask.get_parser().parse_args([])
    settings = {key: copy.deepcopy(MINI_AN4_MODEL[key]) for key in MINI_AN4_KEYS}
    settings["token_list"] = list(TOKENS)
    settings.update(overrides)
    for key, value in settings.items():
        setattr(args, key, value)
    return args


def _write_stats(path, dim):
    """Write a global_mvn statistics file with zero mean and unit variance."""
    np.savez(
        path, count=np.array(10.0), sum=np.zeros(dim), sum_square=np.full(dim, 10.0)
    )
    return str(path)


def _make_optim_args(**overrides):
    """Return the arguments `build_optimizers` reads, plus overrides."""
    options = dict(
        optim="adam",
        optim_conf={"lr": 2.0e-4},
        optim2="adamw",
        optim2_conf={"lr": 1.0e-4},
        sharded_ddp=False,
    )
    options.update(overrides)
    return argparse.Namespace(**options)


def _list_param_ids(optimizer):
    return {id(p) for group in optimizer.param_groups for p in group["params"]}


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """Build the mini_an4 model with every optional extractor and normalizer."""
    stats_dir = tmp_path_factory.mktemp("stats")
    args = _make_model_args(
        normalize="global_mvn",
        normalize_conf={"stats_file": _write_stats(stats_dir / "feats.npz", 80)},
        ying_extract="ying",
        ying_extract_conf={"fs": 16000},
        energy_extract="energy",
        energy_extract_conf={
            "fs": 16000,
            "n_fft": 1024,
            "hop_length": 256,
            "reduction_factor": 1,
        },
        pitch_normalize="global_mvn",
        pitch_normalize_conf={"stats_file": _write_stats(stats_dir / "pitch.npz", 1)},
        energy_normalize="global_mvn",
        energy_normalize_conf={"stats_file": _write_stats(stats_dir / "energy.npz", 1)},
    )
    return GANSVSTask.build_model(args)


def test_add_arguments():
    """Ensure parser construction succeeds."""
    GANSVSTask.get_parser()


def test_add_arguments_help():
    """Ensure parser help exits cleanly."""
    parser = GANSVSTask.get_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--help"])


def test_main_help():
    """Ensure main help exits cleanly."""
    with pytest.raises(SystemExit):
        GANSVSTask.main(cmd=["--help"])


def test_main_print_config():
    """Ensure main print_config exits cleanly."""
    with pytest.raises(SystemExit):
        GANSVSTask.main(cmd=["--print_config"])


def test_main_with_no_args():
    """Ensure main without args exits with usage."""
    with pytest.raises(SystemExit):
        GANSVSTask.main(cmd=[])


def test_print_config_and_load_it(tmp_path):
    """Ensure printed config can be parsed back."""
    config_file = tmp_path / "config.yaml"
    with config_file.open("w") as f:
        GANSVSTask.print_config(f)
    parser = GANSVSTask.get_parser()
    parser.parse_args(["--config", str(config_file)])


@pytest.mark.parametrize("inference", [True, False])
def test_data_names_match_espnet2(inference):
    """The copy keeps espnet2's required and optional data field names."""
    assert GANSVSTask.required_data_names(
        True, inference
    ) == ESPnet2GANSVSTask.required_data_names(True, inference)
    assert GANSVSTask.optional_data_names(
        True, inference
    ) == ESPnet2GANSVSTask.optional_data_names(True, inference)


def test_singing_is_required_only_for_training():
    assert "singing" in GANSVSTask.required_data_names(inference=False)
    assert "singing" not in GANSVSTask.required_data_names(inference=True)
    assert "singing" in GANSVSTask.optional_data_names(inference=True)


def test_task_settings_match_espnet2():
    """The copy keeps espnet2's class choices, trainer and optimizer count."""
    pairs = zip(
        GANSVSTask.class_choices_list,
        ESPnet2GANSVSTask.class_choices_list,
        strict=True,
    )
    for ours, theirs in pairs:
        assert ours.name == theirs.name
        assert ours.classes == theirs.classes
        assert ours.default == theirs.default
    assert GANSVSTask.trainer is ESPnet2GANSVSTask.trainer
    assert GANSVSTask.num_optimizers == ESPnet2GANSVSTask.num_optimizers == 2


@pytest.mark.parametrize("train", [True, False])
def test_collate_fn_pads_sequences_but_not_singer_ids(train):
    collate_fn = GANSVSTask.build_collate_fn(argparse.Namespace(), train)
    assert isinstance(collate_fn, CommonCollateFn)

    sids = np.array([3], dtype=np.int64)
    uttids, batch = collate_fn(
        [
            ("a", {"singing": np.ones(6, dtype=np.float32), "sids": sids}),
            ("b", {"singing": np.ones(4, dtype=np.float32), "sids": sids}),
        ]
    )

    assert uttids == ["a", "b"]
    assert batch["singing"].shape == (2, 6)
    assert batch["singing_lengths"].tolist() == [6, 4]
    assert batch["singing"][1, 4:].tolist() == [0.0, 0.0]
    assert batch["sids"].tolist() == [[3], [3]]
    assert "sids_lengths" not in batch


def test_preprocess_fn_is_none_without_preprocessor():
    """`use_preprocessor: false` builds no preprocessing function."""
    args = argparse.Namespace(use_preprocessor=False)
    assert GANSVSTask.build_preprocess_fn(args, train=True) is None


@pytest.mark.parametrize("train", [True, False])
def test_preprocess_fn_takes_the_hop_length_of_the_features(train):
    args = _make_model_args(use_preprocessor=True, fs=16000)
    preprocess_fn = GANSVSTask.build_preprocess_fn(args, train=train)

    assert isinstance(preprocess_fn, SVSPreprocessor)
    assert preprocess_fn.train is train
    assert preprocess_fn.fs == 16000
    assert preprocess_fn.hop_length == 256
    assert preprocess_fn.token_id_converter.token_list == TOKENS


def test_build_model_builds_every_configured_component(model):
    assert isinstance(model, ESPnetGANSVSModel)
    assert isinstance(model.svs, VITS)
    assert isinstance(model.feats_extract, LogMelFbank)
    assert isinstance(model.score_feats_extract, SyllableScoreFeats)
    assert isinstance(model.pitch_extract, Dio)
    assert isinstance(model.ying_extract, Ying)
    assert isinstance(model.energy_extract, Energy)
    assert isinstance(model.normalize, GlobalMVN)
    assert isinstance(model.pitch_normalize, GlobalMVN)
    assert isinstance(model.energy_normalize, GlobalMVN)
    assert model.postfrontend is None
    assert model.svs.generator.text_encoder.emb_phone.num_embeddings == len(TOKENS)


def test_build_model_reads_the_token_list_file(tmp_path):
    """A token list path is read and replaced by the tokens, for the config."""
    token_file = tmp_path / "tokens.txt"
    token_file.write_text("\n".join(TOKENS) + "\n", encoding="utf-8")
    args = _make_model_args(token_list=str(token_file))

    model = GANSVSTask.build_model(args)

    assert args.token_list == TOKENS
    assert model.svs.generator.text_encoder.emb_phone.num_embeddings == len(TOKENS)


def test_build_model_with_odim_takes_features_from_the_data_loader():
    args = _make_model_args(odim=80)

    model = GANSVSTask.build_model(args)

    assert model.feats_extract is None
    assert args.feats_extract is None
    assert args.feats_extract_conf is None


def test_build_model_rejects_a_token_list_that_is_not_a_path_or_list():
    with pytest.raises(RuntimeError, match="token_list must be str"):
        GANSVSTask.build_model(_make_model_args(token_list=None))


def test_build_model_rejects_an_unknown_svs():
    """An unknown ``svs`` name is reported together with the valid ones."""
    with pytest.raises(ValueError, match="--svs must be one of .*no_such_svs"):
        GANSVSTask.build_model(_make_model_args(svs="no_such_svs"))


def test_build_optimizers_splits_generator_and_discriminator(model):
    """The first optimizer holds the generator, the second the discriminator."""
    optim_g, optim_d = GANSVSTask.build_optimizers(_make_optim_args(), model)

    assert isinstance(optim_g, torch.optim.Adam)
    assert isinstance(optim_d, torch.optim.AdamW)
    assert optim_g.defaults["lr"] == 2.0e-4
    assert optim_d.defaults["lr"] == 1.0e-4
    generator_ids = {id(p) for p in model.svs.generator.parameters()}
    discriminator_ids = {id(p) for p in model.svs.discriminator.parameters()}
    assert _list_param_ids(optim_g) == generator_ids
    assert _list_param_ids(optim_d) == discriminator_ids
    assert generator_ids.isdisjoint(discriminator_ids)


@pytest.mark.parametrize("name", ["optim", "optim2"])
def test_build_optimizers_rejects_unknown_optimizer(model, name):
    """An unknown optimizer name is reported together with the valid ones."""
    args = _make_optim_args(**{name: "no_such_optimizer"})
    with pytest.raises(ValueError, match="must be one of .*no_such_optimizer"):
        GANSVSTask.build_optimizers(args, model)


def test_build_optimizers_sharded_ddp_needs_fairscale(model, monkeypatch):
    """`sharded_ddp` without fairscale installed is a clear error."""
    monkeypatch.setitem(sys.modules, "fairscale", None)
    with pytest.raises(RuntimeError, match="pip install fairscale"):
        GANSVSTask.build_optimizers(_make_optim_args(sharded_ddp=True), model)


def test_build_optimizers_sharded_ddp_wraps_both_optimizers(model, monkeypatch):
    """`sharded_ddp` wraps each optimizer class in fairscale's OSS."""
    calls = []

    def make_oss(params, optim, **optim_conf):
        calls.append((list(params), optim, optim_conf))
        return optim(calls[-1][0], **optim_conf)

    fairscale = types.ModuleType("fairscale")
    fairscale.optim = types.SimpleNamespace(oss=types.SimpleNamespace(OSS=make_oss))
    monkeypatch.setitem(sys.modules, "fairscale", fairscale)

    optimizers = GANSVSTask.build_optimizers(_make_optim_args(sharded_ddp=True), model)

    assert len(optimizers) == 2
    (params_g, class_g, conf_g), (params_d, class_d, conf_d) = calls
    assert class_g is torch.optim.Adam
    assert class_d is torch.optim.AdamW
    assert conf_g == {"lr": 2.0e-4}
    assert conf_d == {"lr": 1.0e-4}
    assert len(params_g) == len(list(model.svs.generator.parameters()))
    assert len(params_d) == len(list(model.svs.discriminator.parameters()))
