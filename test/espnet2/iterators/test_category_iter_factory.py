import pytest
import torch
from omegaconf import OmegaConf

from espnet2.iterators.category_iter_factory import CategoryIterFactory
from espnet2.samplers.category_balanced_sampler import CategoryBalancedSampler
from espnet2.samplers.category_power_sampler import (
    CategoryDatasetPowerSampler,
    CategoryPowerSampler,
)


class DummyDataset:
    def __getitem__(self, item):
        return item


@pytest.fixture()
def category_files(tmp_path):
    category2utt = tmp_path / "category2utt"
    category2utt.write_text(
        "cat0 u0 u1 u2 u3\ncat1 u4 u5 u6 u7\n",
        encoding="utf-8",
    )
    shape_file = tmp_path / "shape"
    shape_file.write_text(
        "".join(f"u{i} 100\n" for i in range(8)),
        encoding="utf-8",
    )
    dataset2utt = tmp_path / "dataset2utt"
    dataset2utt.write_text(
        "ds0 u0 u1 u2 u3\nds1 u4 u5 u6 u7\n",
        encoding="utf-8",
    )
    utt2dataset = tmp_path / "utt2dataset"
    utt2dataset.write_text(
        "".join(f"u{i} {'ds0' if i < 4 else 'ds1'}\n" for i in range(8)),
        encoding="utf-8",
    )
    return {
        "category2utt": str(category2utt),
        "shape": str(shape_file),
        "dataset2utt": str(dataset2utt),
        "utt2dataset": str(utt2dataset),
    }


def test_category_iter_factory_epoch_rebuild_with_num_batches(category_files):
    sampler_args = {
        "category2utt_file": category_files["category2utt"],
        "batch_size": 2,
        "min_batch_size": 1,
        "num_batches": 2,
        "distributed": False,
        "epoch": 1,
    }
    initial_batches = list(CategoryBalancedSampler(**sampler_args))[:2]
    factory = CategoryIterFactory(
        dataset=DummyDataset(),
        batches=initial_batches,
        sampler_args=sampler_args,
        batch_type="catbel",
    )

    epoch2_batches = list(factory.build_iter(2))
    full_epoch2 = list(
        CategoryBalancedSampler(
            category2utt_file=category_files["category2utt"],
            batch_size=2,
            min_batch_size=1,
            epoch=2,
        )
    )

    assert len(full_epoch2) > 2
    assert len(epoch2_batches) == 2
    assert epoch2_batches == full_epoch2[:2]
    assert sampler_args["epoch"] == 1

    zero_factory = CategoryIterFactory(
        dataset=DummyDataset(),
        batches=initial_batches,
        sampler_args={**sampler_args, "num_batches": 0},
        batch_type="catbel",
    )
    assert list(zero_factory.build_iter(2)) == []


def test_category_iter_factory_epoch_rebuild_minimal_sampler_args(category_files):
    sampler_args = {
        "category2utt_file": category_files["category2utt"],
        "batch_size": 2,
    }
    initial_batches = list(CategoryBalancedSampler(**sampler_args, epoch=1))
    factory = CategoryIterFactory(
        dataset=DummyDataset(),
        batches=initial_batches,
        sampler_args=sampler_args,
        batch_type="catbel",
    )

    epoch2_batches = list(factory.build_iter(2))
    expected_epoch2 = list(CategoryBalancedSampler(**sampler_args, epoch=2))

    assert epoch2_batches == expected_epoch2
    assert "epoch" not in sampler_args


def test_category_iter_factory_without_sampler_args():
    batches = [["u0", "u1"], ["u2", "u3"]]
    factory = CategoryIterFactory(dataset=DummyDataset(), batches=batches)

    assert list(factory.build_iter(1)) == batches
    assert list(factory.build_iter(2)) == batches


def test_category_iter_factory_omegaconf_sampler_args_catbel(category_files):
    cfg = OmegaConf.create(
        {
            "category2utt_file": category_files["category2utt"],
            "batch_size": 2,
        }
    )
    OmegaConf.set_struct(cfg, True)
    initial_batches = list(
        CategoryBalancedSampler(
            category2utt_file=category_files["category2utt"],
            batch_size=2,
            epoch=1,
        )
    )
    factory = CategoryIterFactory(
        dataset=DummyDataset(),
        batches=initial_batches,
        sampler_args=cfg,
        batch_type="catbel",
    )

    epoch2_batches = list(factory.build_iter(2))
    expected_epoch2 = list(
        CategoryBalancedSampler(
            category2utt_file=category_files["category2utt"],
            batch_size=2,
            epoch=2,
        )
    )
    assert epoch2_batches == expected_epoch2


@pytest.mark.parametrize("batch_type", ["catpow", "catpow_balance_dataset"])
def test_category_iter_factory_omegaconf_sampler_args_power(category_files, batch_type):
    raw_args = {
        "category2utt_file": category_files["category2utt"],
        "shape_files": [category_files["shape"]],
        "batch_bins": 300,
        "min_batch_size": 1,
        "max_batch_size": 4,
    }
    if batch_type == "catpow_balance_dataset":
        raw_args["dataset2utt_file"] = category_files["dataset2utt"]
        raw_args["utt2dataset_file"] = category_files["utt2dataset"]
        sampler_cls = CategoryDatasetPowerSampler
    else:
        sampler_cls = CategoryPowerSampler

    cfg = OmegaConf.create(raw_args)
    OmegaConf.set_struct(cfg, True)
    initial_batches = list(sampler_cls(**raw_args, epoch=1))
    factory = CategoryIterFactory(
        dataset=DummyDataset(),
        batches=initial_batches,
        sampler_args=cfg,
        batch_type=batch_type,
    )

    epoch2_batches = list(factory.build_iter(2))
    expected_epoch2 = list(sampler_cls(**raw_args, epoch=2))
    assert epoch2_batches == expected_epoch2


def test_category_iter_factory_distributed_rebuild_with_num_batches(
    category_files, monkeypatch
):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)

    sampler_args = {
        "category2utt_file": category_files["category2utt"],
        "batch_size": 4,
        "min_batch_size": 2,
        "num_batches": 1,
        "distributed": True,
    }
    initial_batches = list(CategoryBalancedSampler(**sampler_args, epoch=1))[:1]
    factory = CategoryIterFactory(
        dataset=DummyDataset(),
        batches=initial_batches,
        sampler_args=sampler_args,
        batch_type="catbel",
    )

    epoch2_batches = list(factory.build_iter(2))
    full_epoch2 = list(CategoryBalancedSampler(**sampler_args, epoch=2))
    assert len(full_epoch2) > 1
    assert len(epoch2_batches) == 1
    assert epoch2_batches == [batch[1::2] for batch in full_epoch2[:1]]
