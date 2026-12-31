import argparse
import logging

import configargparse
import pytest
import torch
import yaml

from espnet2.layers.create_adapter import create_adapter
from espnet2.layers.lora import lora_state_dict
from espnet2.tasks import abs_task
from espnet2.tasks.abs_task import AbsTask
from espnet2.torch_utils.device_funcs import force_gatherable
from espnet2.torch_utils.initialize import initialize
from espnet2.torch_utils.load_pretrained_model import load_pretrained_model
from espnet2.train.abs_espnet_model import AbsESPnetModel
from espnet2.train.collate_fn import CommonCollateFn
from espnet2.train.distributed_utils import DistributedOption


class DummyModel(AbsESPnetModel):
    def __init__(self):
        super().__init__()
        self.layer1 = torch.nn.Linear(1, 1)
        self.layer2 = torch.nn.Linear(1, 1)

    def collect_feats(self):
        return {}

    def forward(self, x, x_lengths, **kwargs):
        x = self.layer1(x)
        x = self.layer2(x)
        retval = {
            "loss": x.mean(),
            "stats": {"loss": x.mean()},
            "weight": len(x),
            "optim_idx": torch.randint(0, 2, [1]),
        }
        return force_gatherable(retval, device=x.device)


class TestTask(AbsTask):
    num_optimizers: int = 2

    @classmethod
    def add_task_arguments(cls, parser):
        pass

    @classmethod
    def build_collate_fn(cls, args, train):
        return CommonCollateFn()

    @classmethod
    def build_preprocess_fn(cls, args, train):
        return None

    @classmethod
    def required_data_names(cls, train=True, inference=False):
        if not inference:
            retval = ("x",)
        else:
            # Recognition mode
            retval = ("x",)
        return retval

    @classmethod
    def optional_data_names(cls, train=True, inference=False):
        retval = ()
        return retval

    @classmethod
    def build_model(cls, args):
        model = DummyModel()
        return model

    @classmethod
    def build_optimizers(cls, args, model):
        optim = torch.optim.Adam(model.layer1.parameters())
        optim2 = torch.optim.Adam(model.layer2.parameters())
        optimizers = [optim, optim2]
        return optimizers


class InitTask(TestTask):
    """A task that initializes what it builds, as the real ones do."""

    @classmethod
    def build_model(cls, args):
        model = DummyModel()
        if getattr(args, "init", None) is not None:
            initialize(model, args.init)
        return model


@pytest.mark.parametrize("parser", [configargparse.ArgumentParser(), None])
def test_add_arguments(parser):
    AbsTask.get_parser()


def test_add_augmentation_arguments_defaults():
    parser = argparse.ArgumentParser()
    AbsTask.add_augmentation_arguments(parser)
    args = parser.parse_args([])
    assert vars(args) == dict(
        rir_scp=None,
        rir_apply_prob=1.0,
        noise_scp=None,
        noise_apply_prob=1.0,
        noise_db_range="13_15",
        short_noise_thres=0.5,
    )


def test_add_augmentation_arguments_parses_values():
    parser = argparse.ArgumentParser()
    AbsTask.add_augmentation_arguments(parser)
    args = parser.parse_args(
        ["--rir_scp", "rir.scp", "--noise_scp", "none", "--noise_apply_prob", "0.3"]
    )
    assert args.rir_scp == "rir.scp"
    assert args.noise_scp is None
    assert args.noise_apply_prob == 0.3


def test_add_augmentation_arguments_without_short_noise_thres():
    parser = argparse.ArgumentParser()
    AbsTask.add_augmentation_arguments(parser, short_noise_thres=False)
    assert "short_noise_thres" not in vars(parser.parse_args([]))


def test_add_arguments_help():
    parser = AbsTask.get_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--help"])


def test_main_help():
    with pytest.raises(SystemExit):
        AbsTask.main(cmd=["--help"])


def test_main_print_config():
    with pytest.raises(SystemExit):
        AbsTask.main(cmd=["--print_config"])


def test_main_with_no_args():
    with pytest.raises(SystemExit):
        AbsTask.main(cmd=[])


def test_print_config_and_load_it(tmp_path):
    config_file = tmp_path / "config.yaml"
    with config_file.open("w") as f:
        AbsTask.print_config(f)
    parser = AbsTask.get_parser()
    parser.parse_args(["--config", str(config_file)])


def test_build_model_from_file_accepts_lightning_checkpoint(tmp_path):
    config_file = tmp_path / "config.yaml"
    model_file = tmp_path / "model.pth"

    with config_file.open("w", encoding="utf-8") as f:
        yaml.safe_dump({}, f)

    expected = DummyModel()
    with torch.no_grad():
        expected.layer1.weight.fill_(1.25)
        expected.layer1.bias.fill_(2.5)
        expected.layer2.weight.fill_(3.75)
        expected.layer2.bias.fill_(5.0)

    torch.save({"state_dict": expected.state_dict()}, model_file)

    loaded_model, args = TestTask.build_model_from_file(
        config_file=config_file,
        model_file=model_file,
        device="cpu",
    )

    assert isinstance(args, argparse.Namespace)
    for name, parameter in expected.state_dict().items():
        assert torch.equal(loaded_model.state_dict()[name], parameter)


# FIXME(kamo): This is an integration test, so it's hard to reduce time
@pytest.mark.execution_timeout(50)
def test_main(tmp_path):
    train_text = tmp_path / "train.txt"
    with train_text.open("w") as f:
        f.write("a 10,1\n")

    TestTask.main(
        cmd=[
            "--output_dir",
            str(tmp_path / "out"),
            "--train_data_path_and_name_and_type",
            f"{train_text},x,rand_float",
            "--train_shape_file",
            str(train_text),
            "--valid_data_path_and_name_and_type",
            f"{train_text},x,rand_float",
            "--valid_shape_file",
            str(train_text),
            "--batch_size",
            "1",
            "--batch_type",
            "unsorted",
            "--max_epoch",
            "1",
        ]
    )


def test_an_init_this_version_removed_does_not_stop_a_model_loading(tmp_path, caplog):
    """A checkpoint says how it was initialised; this version may not know it.

    `init: chainer` was one of six choices until it was removed in June 2025,
    and espnet_model_zoo's daily run found it still published: jv_openslr35,
    trained on espnet 0.9.7, failed with `Unknown initialization: chainer`.
    The setting cannot matter when loading - the weights come from the file -
    so it is ignored, with a line saying so.
    """
    config_file = tmp_path / "config.yaml"
    model_file = tmp_path / "model.pth"
    with config_file.open("w", encoding="utf-8") as f:
        yaml.safe_dump({"init": "chainer"}, f)
    torch.save(DummyModel().state_dict(), model_file)

    with caplog.at_level(logging.WARNING):
        _, args = TestTask.build_model_from_file(
            config_file=config_file, model_file=model_file, device="cpu"
        )

    assert args.init is None
    assert "init=chainer" in caplog.text


def test_without_a_checkpoint_an_unknown_init_is_still_an_error(tmp_path):
    """Nothing overwrites the parameters then, so the setting is all there is.

    Building from a config alone - no model file - leaves the model with
    whatever the initialization gives it. Quietly using the default instead
    of the one the config asked for would be a different model with no sign
    of it.
    """
    config_file = tmp_path / "config.yaml"
    with config_file.open("w", encoding="utf-8") as f:
        yaml.safe_dump({"init": "chainer"}, f)

    with pytest.raises(ValueError, match="Unknown initialization: chainer"):
        InitTask.build_model_from_file(config_file=config_file, device="cpu")


def test_an_init_this_version_has_is_left_alone(tmp_path):
    """Not a blanket "ignore init when loading": it still applies.

    load_state_dict here is not strict, so a parameter the checkpoint does
    not carry keeps whatever the initialization gave it.
    """
    args = argparse.Namespace(init="xavier_uniform")

    abs_task._drop_init_this_version_removed(args)

    assert args.init == "xavier_uniform"


def test_a_misspelled_init_is_still_reported_when_training():
    """Ignoring is for loading a checkpoint; building one still refuses."""
    with pytest.raises(ValueError, match="Unknown initialization: xavier"):
        initialize(DummyModel(), "xavier")


def _make_iter_factory_args(tmp_path, extra_args):
    data_file = tmp_path / "data.txt"
    data_file.write_text("a 10,1\nb 12,1\n", encoding="utf-8")
    parser = TestTask.get_parser()
    return parser.parse_args(
        [
            "--train_data_path_and_name_and_type",
            f"{data_file},x,rand_float",
            "--train_shape_file",
            str(data_file),
            "--valid_data_path_and_name_and_type",
            f"{data_file},x,rand_float",
            "--valid_shape_file",
            str(data_file),
            "--batch_size",
            "1",
            *extra_args,
        ]
    )


def test_build_iter_factory_valid_sequence_inherits_category_batch_type(tmp_path):
    args = _make_iter_factory_args(
        tmp_path,
        [
            "--iterator_type",
            "category",
            "--batch_type",
            "catbel",
            "--valid_iterator_type",
            "sequence",
        ],
    )
    with pytest.raises(ValueError) as exc_info:
        TestTask.build_iter_factory(
            args, DistributedOption(distributed=False), mode="valid"
        )

    msg = str(exc_info.value)
    assert "[valid]" in msg
    assert "catbel" in msg
    assert "valid_iterator_type='sequence'" in msg
    assert "inherited from --batch_type because --valid_batch_type is not set" in msg
    assert "unsorted" in msg
    assert "--valid_iterator_type category" not in msg
    assert "--iterator_type category" not in msg


def test_build_iter_factory_valid_sequence_explicit_category_valid_batch_type(tmp_path):
    args = _make_iter_factory_args(
        tmp_path,
        [
            "--iterator_type",
            "category",
            "--batch_type",
            "catbel",
            "--valid_iterator_type",
            "sequence",
            "--valid_batch_type",
            "catpow",
        ],
    )
    with pytest.raises(ValueError) as exc_info:
        TestTask.build_iter_factory(
            args, DistributedOption(distributed=False), mode="valid"
        )

    msg = str(exc_info.value)
    assert "[valid]" in msg
    assert "valid_batch_type='catpow'" in msg
    assert "valid_iterator_type='sequence'" in msg
    assert "inherited from --batch_type" not in msg
    assert "unsorted" in msg
    assert "--valid_iterator_type category" not in msg
    assert "--iterator_type category" not in msg


def test_build_iter_factory_valid_default_sequence_explicit_valid_batch_type(tmp_path):
    args = _make_iter_factory_args(
        tmp_path,
        [
            "--iterator_type",
            "sequence",
            "--batch_type",
            "folded",
            "--valid_batch_type",
            "catbel",
        ],
    )
    with pytest.raises(ValueError) as exc_info:
        TestTask.build_iter_factory(
            args, DistributedOption(distributed=False), mode="valid"
        )

    msg = str(exc_info.value)
    assert "[valid]" in msg
    assert "valid_batch_type='catbel'" in msg
    assert "iterator_type='sequence'" in msg
    assert "inherited from --batch_type" not in msg
    assert "unsorted" in msg
    assert "--valid_iterator_type category" not in msg
    assert "--iterator_type category" not in msg


def test_build_iter_factory_train_sequence_category_batch_type(tmp_path):
    args = _make_iter_factory_args(
        tmp_path,
        [
            "--iterator_type",
            "sequence",
            "--batch_type",
            "catpow_balance_dataset",
        ],
    )
    with pytest.raises(ValueError) as exc_info:
        TestTask.build_iter_factory(
            args, DistributedOption(distributed=False), mode="train"
        )

    msg = str(exc_info.value)
    assert "[train]" in msg
    assert "batch_type='catpow_balance_dataset'" in msg
    assert "iterator_type='sequence'" in msg
    assert "--iterator_type category" in msg


def test_build_iter_factory_sequence_unknown_batch_type_no_category_hint(tmp_path):
    args = _make_iter_factory_args(
        tmp_path,
        [
            "--iterator_type",
            "category",
            "--batch_type",
            "folded",
            "--valid_iterator_type",
            "sequence",
        ],
    )
    with pytest.raises(ValueError) as exc_info:
        TestTask.build_iter_factory(
            args,
            DistributedOption(distributed=False),
            mode="valid",
            kwargs={"batch_type": "unknown"},
        )

    msg = str(exc_info.value)
    assert "[valid]" in msg
    assert "unknown" in msg
    assert "valid_iterator_type='sequence'" in msg
    assert "Please specify batch_type in" in msg
    assert "--batch_type" not in msg
    assert "inherited from --batch_type" not in msg
    assert "category" not in msg


def test_build_category_iter_factory_unknown_batch_type_message(tmp_path):
    (tmp_path / "category2utt").write_text("cat1 a b\n", encoding="utf-8")
    args = _make_iter_factory_args(
        tmp_path,
        [
            "--iterator_type",
            "category",
            "--batch_type",
            "catbel",
        ],
    )
    with pytest.raises(ValueError) as exc_info:
        TestTask.build_iter_factory(
            args,
            DistributedOption(distributed=False),
            mode="train",
            kwargs={"batch_type": "unknown"},
        )

    msg = str(exc_info.value)
    assert "is not supported when iterator_type=category. Please specify" in msg
    assert "catbel" in msg
    assert "dict_keys" not in msg


def test_build_iter_factory_valid_sequence_unsorted_with_train_category_trial_keys(
    tmp_path,
):
    train_dir = tmp_path / "train"
    valid_dir = tmp_path / "valid"
    train_dir.mkdir()
    valid_dir.mkdir()
    train_file = train_dir / "shape.txt"
    valid_file = valid_dir / "shape.txt"
    train_file.write_text("utt1 10,1\nutt2 12,1\nutt3 11,1\n", encoding="utf-8")
    valid_file.write_text("utt1*utt2 10,1\nutt3*utt4 12,1\n", encoding="utf-8")
    (train_dir / "category2utt").write_text(
        "spk1 utt1 utt2\nspk2 utt3\n", encoding="utf-8"
    )
    (valid_dir / "category2utt").write_text(
        "spk1 utt1 utt2\nspk2 utt3 utt4\n", encoding="utf-8"
    )

    parser = TestTask.get_parser()
    args = parser.parse_args(
        [
            "--train_data_path_and_name_and_type",
            f"{train_file},x,rand_float",
            "--train_shape_file",
            str(train_file),
            "--valid_data_path_and_name_and_type",
            f"{valid_file},x,rand_float",
            "--valid_shape_file",
            str(valid_file),
            "--batch_size",
            "1",
            "--iterator_type",
            "category",
            "--batch_type",
            "catbel",
            "--valid_iterator_type",
            "sequence",
            "--valid_batch_type",
            "unsorted",
        ]
    )

    iter_factory = TestTask.build_iter_factory(
        args, DistributedOption(distributed=False), mode="valid"
    )
    keys = [key for batch_keys, _ in iter_factory.build_iter(0) for key in batch_keys]
    assert keys == ["utt1*utt2", "utt3*utt4"]


@pytest.mark.parametrize("save_strategy", ["adapter_only", "required_grad_only"])
def test_build_model_from_file_loads_the_frozen_params(tmp_path, save_strategy):
    """The frozen weights come from init_param, the adapters from the checkpoint."""
    adapter_conf = {"rank": 1, "alpha": 1, "target_modules": ["layer1"]}
    pretrained = DummyModel()
    torch.save(pretrained.state_dict(), tmp_path / "pretrained.pth")

    trained = DummyModel()
    create_adapter(trained, "lora", adapter_conf)
    load_pretrained_model(f"{tmp_path}/pretrained.pth", trained, False)
    trained.train()
    with torch.no_grad():
        trained.layer1.lora_A.fill_(1.0)
        trained.layer1.lora_B.fill_(2.0)
    trained.eval()
    torch.save(lora_state_dict(trained), tmp_path / "model.pth")

    config = {
        "use_adapter": True,
        "adapter": "lora",
        "adapter_conf": adapter_conf,
        "save_strategy": save_strategy,
        "init_param": [f"{tmp_path}/pretrained.pth"],
        "ignore_init_mismatch": False,
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    model, _ = TestTask.build_model_from_file(
        tmp_path / "config.yaml", tmp_path / "model.pth"
    )
    for name in ("layer1", "layer2"):
        expected, actual = getattr(trained, name), getattr(model, name)
        torch.testing.assert_close(actual.weight, expected.weight)
        torch.testing.assert_close(actual.bias, expected.bias)

    (tmp_path / "pretrained.pth").unlink()
    with pytest.raises(FileNotFoundError, match="init_param"):
        TestTask.build_model_from_file(tmp_path / "config.yaml", tmp_path / "model.pth")
