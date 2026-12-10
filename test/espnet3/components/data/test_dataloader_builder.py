from pathlib import Path

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import BatchSampler, Sampler

from espnet3.components.data import data_organizer as data_organizer_module
from espnet3.components.data.data_organizer import DataOrganizer, do_nothing
from espnet3.components.data.dataloader import DataLoaderBuilder
from espnet3.components.data.dataset import ShardedDataset
from espnet3.components.data.epoch_sync_iterator import EpochSyncIterator
from espnet3.utils.config_utils import load_config_with_defaults

# | Test Name                                         | Description                                                    | # noqa: E501
# |--------------------------------------------------|----------------------------------------------------------------| # noqa: E501
# | test_batch_sampler_only                          | Builds loader using batch_sampler without batch_size/shuffle   | # noqa: E501
# | test_sampler_only                                | Builds loader using sampler                                    | # noqa: E501
# | test_collate_fn_none                             | Uses default_collate when collate_fn is None                   | # noqa: E501
# | test_common_collate_fn                           | Uses CommonCollateFn and checks audio/audio_lengths in batch   | # noqa: E501
# | test_custom_collate_fn                           | Uses custom collate function and checks batch structure        | # noqa: E501
# | test_sampler_and_batch_sampler_conflict          | Raises when sampler and batch_sampler are both set             | # noqa: E501
# | test_iter_factory_from_default_yaml_with_organizer | Builds iter_factory from YAML and validates batch            | # noqa: E501
# | test_iter_factory_with_collate_fn                | Prefers config-defined collate_fn over argument                | # noqa: E501
# | test_iter_factory_drops_tail_batches_for_ddp     | Drops tail batches for DDP to match world size                 | # noqa: E501

# ===============================================================
# Test Case Summary for DataLoaderBuilder
# ===============================================================
#
# Standard PyTorch DataLoader mode
# | Test Name                          | Description                                                              | # noqa: E501
# |-----------------------------------|--------------------------------------------------------------------------| # noqa: E501
# | test_batch_sampler_only           | Uses only batch_sampler and omits batch_size and shuffle                | # noqa: E501
# | test_sampler_only                 | Uses only sampler to drive the dataloader                               | # noqa: E501
# | test_collate_fn_none              | Sets collate_fn=None to use PyTorch's default_collate                   | # noqa: E501
# | test_common_collate_fn            | Uses CommonCollateFn and checks audio/audio_lengths formatting          | # noqa: E501
# | test_custom_collate_fn            | Uses a custom collate function and checks the batch structure           | # noqa: E501
# | test_sampler_and_batch_sampler_conflict | Ensures AssertionError if both sampler and batch_sampler are defined  | # noqa: E501
#
# IterFactory Mode & YAML-based Integration
# | Test Name                          | Description                                                              | # noqa: E501
# |-----------------------------------|--------------------------------------------------------------------------| # noqa: E501
# | test_iter_factory_from_default_yaml_with_organizer | Uses a real YAML config with iter_factory and verifies batch structure | # noqa: E501
# | test_iter_factory_with_collate_fn | Confirms config-defined collate_fn takes precedence over argument       | # noqa: E501
#
# Note:
# - DummyDataset and DummyDatasetSameLength are used to simulate real-world data layout
# - All `DataLoaderBuilder.build(mode)` modes are exercised: standard, iter_factory

DUMMY_DATA_SRC = "dummy/asr"
DUMMY_DATASET_TARGET = (
    "test.espnet3.components.data.test_dataloader_builder.DummyDataset"
)
DUMMY_SAME_LENGTH_DATASET_TARGET = (
    "test.espnet3.components.data.test_dataloader_builder." "DummyDatasetSameLength"
)
DUMMY_SAMPLER_TARGET = (
    "test.espnet3.components.data.test_dataloader_builder." "DummySampler"
)
DUMMY_BATCH_SAMPLER_TARGET = (
    "test.espnet3.components.data.test_dataloader_builder." "DummyBatchSampler"
)
DUMMY_SHARDED_DATASET_TARGET = (
    "test.espnet3.components.data.test_dataloader_builder.DummyShardedDataset"
)
DUMMY_MISSING_SHARD_TARGET = (
    "test.espnet3.components.data.test_dataloader_builder." "DummyMissingShardMethod"
)
DUMMY_SHARDED_DATA_SRC = "dummy/sharded"
TEMPLATE_DIR = Path(__file__).resolve().parents[4] / "egs3" / "TEMPLATE"


# -------- Dummy components for testing --------


class DummyDataset:
    def __init__(self, path=None):
        self.data = [{"audio": np.random.random(16000 * (i + 1))} for i in range(10)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class DummyDatasetSameLength:
    def __init__(self, path=None):
        self.data = [{"audio": np.random.random(16000)} for i in range(10)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class DummySampler(Sampler):
    def __init__(self, data_source):
        self.data_source = data_source

    def __iter__(self):
        return iter(range(len(self.data_source)))

    def __len__(self):
        return len(self.data_source)


class DummyBatchSampler(BatchSampler):
    def __init__(self, data_source):
        self.batches = [list(range(0, 5)), list(range(5, 10))]

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def dummy_collate_fn(batch):
    return {"custom_collated": batch}


class DummyShardedDataset(ShardedDataset):
    def __init__(
        self, shard_id: int = 0, total_shards: int = 2, dist_world_size: int = 1
    ):
        self.shard_id = shard_id
        self.total_shards = total_shards
        self.dist_world_size = dist_world_size
        self.data = [
            {"text": f"shard{shard_id}_sample0"},
            {"text": f"shard{shard_id}_sample1"},
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    def shard(self, idx: int):
        return DummyShardedDataset(
            shard_id=idx,
            total_shards=self.total_shards,
            dist_world_size=self.dist_world_size,
        )


class DummyMissingShardMethod:
    def __init__(self, total_shards=2, dist_world_size=1):
        self.total_shards = total_shards
        self.dist_world_size = dist_world_size

    def __len__(self):
        return 0

    def __getitem__(self, idx):
        raise IndexError


@pytest.fixture(autouse=True)
def patch_dataset_reference(monkeypatch):
    def _instantiate_dataset_reference(config, recipe_dir=None):
        plain = (
            OmegaConf.to_container(config, resolve=False)
            if OmegaConf.is_config(config)
            else dict(config)
        )
        dataset = plain.get("dataset")
        if dataset is not None:
            if isinstance(dataset, (dict, DictConfig)):
                return instantiate(dataset)
            return dataset
        if plain.get("data_src") == DUMMY_SHARDED_DATA_SRC:
            return DummyShardedDataset()
        return DummyDataset()

    monkeypatch.setattr(
        data_organizer_module,
        "instantiate_dataset_reference",
        _instantiate_dataset_reference,
    )


class DummyIterFactory:
    def __init__(self, dataset, batches, **kwargs):
        self.dataset = dataset
        self.batches = list(batches)

    def build_iter(self, epoch, shuffle=False):
        return list(self.batches)


# -------- Config mocks --------


def make_standard_dataloader_config(sampler=None, batch_sampler=None, collate_fn=None):
    dataloader_config = dict(
        batch_size=2,
        shuffle=False,
        drop_last=False,
        iter_factory=None,
    )
    config = dict(
        dataloader=dict(train=dataloader_config),
        sampler=sampler,
        batch_sampler=batch_sampler,
    )
    return OmegaConf.create(config)


def make_dataset_config(dataset_target, dataset_kwargs=None):
    dataset_kwargs = dataset_kwargs or {}
    config = {
        "_target_": "espnet3.components.data.data_organizer.DataOrganizer",
        "train": [
            {
                "name": "train_dummy",
                "dataset": {"_target_": dataset_target, **dataset_kwargs},
            }
        ],
        "valid": [
            {
                "name": "valid_dummy",
                "dataset": {"_target_": dataset_target, **dataset_kwargs},
            }
        ],
    }
    return OmegaConf.create(config)


def build_organizer(dataset_target, dataset_kwargs=None):
    config = make_dataset_config(dataset_target, dataset_kwargs=dataset_kwargs)
    return instantiate(config)


def build_builder(dataset, config, collate_fn, num_device, epoch):
    return DataLoaderBuilder(
        dataset=dataset,
        config=config,
        collate_fn=collate_fn,
        num_device=num_device,
        epoch=epoch,
    )


def _collect_shard_ids(loader):
    shard_ids = set()
    for batch in loader:
        if isinstance(batch, dict):
            text = batch["text"][0]
        elif isinstance(batch, tuple):
            text = batch[1]["text"][0]
        else:
            text = batch[0]["text"]
        shard_ids.add(text.split("_")[0])
    return shard_ids


# -------- Standard PyTorch DataLoader mode --------


def test_batch_sampler_only():
    organizer = build_organizer(DUMMY_DATASET_TARGET)
    config = make_standard_dataloader_config(
        batch_sampler={"_target_": DUMMY_BATCH_SAMPLER_TARGET}
    )
    # We don't need batch size for batch sampler
    del config.dataloader.train.batch_size
    del config.dataloader.train.shuffle
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    loader = builder.build("train")
    assert "DummyBatchSampler" in str(loader.batch_sampler.__class__)


def test_sampler_only():
    organizer = build_organizer(DUMMY_DATASET_TARGET)
    config = make_standard_dataloader_config(sampler={"_target_": DUMMY_SAMPLER_TARGET})
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    loader = builder.build("train")
    assert "DummySampler" in str(loader.sampler.__class__)


def test_collate_fn_none():
    organizer = build_organizer(DUMMY_SAME_LENGTH_DATASET_TARGET)
    config = make_standard_dataloader_config()
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    loader = builder.build("train")
    batch = next(iter(loader))
    assert isinstance(batch, dict)
    assert isinstance(batch["audio"], torch.Tensor)  # default_collate used


def test_common_collate_fn():
    from espnet2.train.collate_fn import CommonCollateFn

    config = {
        "train": [
            {
                "name": "train_dummy",
                "data_src": DUMMY_DATA_SRC,
            }
        ],
    }
    config = OmegaConf.create(config)
    organizer = DataOrganizer(
        train=config["train"],
        valid=config["train"],
        preprocessor=do_nothing,
    )
    config = make_standard_dataloader_config()
    collate_fn = CommonCollateFn(int_pad_value=-1)
    organizer.train.use_espnet_collator = True
    builder = build_builder(
        organizer.train, config, collate_fn=collate_fn, num_device=1, epoch=0
    )
    loader = builder.build("train")
    batch = next(iter(loader))
    assert isinstance(batch[0], list)
    assert isinstance(batch[1], dict)
    assert "audio" in batch[1]
    assert "audio_lengths" in batch[1]


def test_custom_collate_fn():
    organizer = build_organizer(DUMMY_DATASET_TARGET)
    config = make_standard_dataloader_config()
    builder = build_builder(
        organizer.train, config, collate_fn=dummy_collate_fn, num_device=1, epoch=0
    )
    loader = builder.build("train")
    batch = next(iter(loader))
    assert "custom_collated" in batch


def test_sampler_and_batch_sampler_conflict():
    organizer = build_organizer(DUMMY_DATASET_TARGET)
    config = make_standard_dataloader_config(
        sampler={"_target_": DUMMY_SAMPLER_TARGET},
        batch_sampler={"_target_": DUMMY_BATCH_SAMPLER_TARGET},
    )
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    with pytest.raises(
        AssertionError, match="Cannot specify both sampler and batch_sampler"
    ):
        _ = builder._build_standard_dataloader(config.dataloader.train, mode="train")


@pytest.mark.parametrize(
    "template", ["esp2_asr", "esp2_cls", "esp2_enh", "esp2_lid", "esp2_st"]
)
def test_template_dataloader_config_builds_standard_loaders(template, monkeypatch):
    # Sharding is configured on the dataset; the standard path forwards every
    # remaining dataloader key to torch.utils.data.DataLoader.
    template_config = OmegaConf.load(TEMPLATE_DIR / template / "conf/training.yaml")
    dataloader_config = OmegaConf.to_container(
        template_config.dataloader, resolve=False
    )
    for mode in ("train", "valid"):
        dataloader_config[mode].update(iter_factory=None, batch_size=2)
    config = OmegaConf.create({"dataloader": dataloader_config})

    received_kwargs = []

    class RecordingDataLoader(torch.utils.data.DataLoader):
        def __init__(self, *args, **kwargs):
            received_kwargs.append(set(kwargs))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(torch.utils.data, "DataLoader", RecordingDataLoader)
    organizer = build_organizer(DUMMY_SAME_LENGTH_DATASET_TARGET)

    for mode in ("train", "valid"):
        builder = build_builder(
            getattr(organizer, mode), config, collate_fn=None, num_device=1, epoch=0
        )
        loader = builder.build(mode)

        assert isinstance(loader, RecordingDataLoader)
        batches = list(loader)
        assert len(batches) == 5
        assert batches[0]["audio"].shape == (2, 16000)

    assert len(received_kwargs) == 2
    for kwargs in received_kwargs:
        assert not kwargs & {"total_shards", "dist_world_size"}


# -------- IterFactory Mode & YAML-based Integration --------


def test_iter_factory_from_default_yaml_with_organizer(tmp_path):
    config = {
        "train": [
            {
                "name": "train_dummy",
                "data_src": DUMMY_DATA_SRC,
            }
        ],
    }
    config = OmegaConf.create(config)
    organizer = DataOrganizer(
        train=config["train"],
        valid=config["train"],
        preprocessor=do_nothing,
    )
    yaml_text = """
dataloader:
  train:
    iter_factory:
      _target_: espnet2.iterators.sequence_iter_factory.SequenceIterFactory
      shuffle: true
      collate_fn:
        _target_: espnet2.train.collate_fn.CommonCollateFn
        int_pad_value: -1
      batches:
        shape_files:
          - test_utils/espnet3/stats/stats_dummy
        type: unsorted
        batch_size: 2
        batch_bins: 4000000
"""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml_text)

    cfg = load_config_with_defaults(str(config_path))
    organizer.train.use_espnet_collator = True
    builder = build_builder(
        dataset=organizer.train,
        config=cfg,
        collate_fn=None,  # Defined on config
        num_device=1,
        epoch=0,
    )
    loader = builder.build("train")
    batch = next(iter(loader))
    assert len(batch[0]) == 2
    assert "audio" in batch[1]
    assert "audio_lengths" in batch[1]


def test_iter_factory_with_collate_fn(tmp_path):
    # For this case the collate_fn in configuration is used.
    # The collate_fn in DataloaderBuilder.__init__ is only used in standard dataloader.
    config = {
        "train": [
            {
                "name": "train_dummy",
                "data_src": DUMMY_DATA_SRC,
            }
        ],
    }
    config = OmegaConf.create(config)
    organizer = DataOrganizer(
        train=config["train"],
        valid=config["train"],
        preprocessor=do_nothing,
    )
    yaml_text = """
dataloader:
  train:
    iter_factory:
      _target_: espnet2.iterators.sequence_iter_factory.SequenceIterFactory
      shuffle: true
      collate_fn:
        _target_: espnet2.train.collate_fn.CommonCollateFn
        int_pad_value: -1
      batches:
        shape_files:
          - test_utils/espnet3/stats/stats_dummy
        type: unsorted
        batch_size: 2
        batch_bins: 4000000
"""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml_text)

    cfg = load_config_with_defaults(str(config_path))
    organizer.train.use_espnet_collator = True
    builder = build_builder(
        dataset=organizer.train,
        config=cfg,
        collate_fn=dummy_collate_fn,  # Defined on config
        num_device=1,
        epoch=0,
    )
    loader = builder.build("train")
    batch = next(iter(loader))
    print(batch)
    assert len(batch[0]) == 2
    assert "audio" in batch[1]
    assert "audio_lengths" in batch[1]


@pytest.mark.parametrize("batch_type", ["catbel", "catpow", "catpow_balance_dataset"])
@pytest.mark.parametrize(
    "epoch,sampler_epoch,expected_epoch",
    [(0, None, 1), (3, None, 4), (0, 0, 0), (3, 17, 17)],
)
def test_iter_factory_dispatches_category_sampler(
    monkeypatch, batch_type, epoch, sampler_epoch, expected_epoch
):
    import espnet3.components.data.dataloader as dl

    captured = {}

    def _fake_build_category_batch_sampler(**kwargs):
        captured.update(kwargs)
        return [["0", "1"], ["2", "3"]], kwargs

    monkeypatch.setattr(
        dl, "build_category_batch_sampler", _fake_build_category_batch_sampler
    )

    batch_config = {"type": batch_type, "num_batches": 1}
    if sampler_epoch is not None:
        batch_config["epoch"] = sampler_epoch
    config = OmegaConf.create(
        {
            "dataloader": {
                "train": {
                    "iter_factory": {
                        "_target_": (
                            "test.espnet3.components.data."
                            "test_dataloader_builder.DummyIterFactory"
                        ),
                        "batches": batch_config,
                    }
                }
            }
        }
    )
    organizer = build_organizer(DUMMY_DATASET_TARGET)
    builder = DataLoaderBuilder(
        dataset=organizer.train,
        config=config,
        collate_fn=None,
        num_device=1,
        epoch=epoch,
    )

    assert list(builder.build("train")) == [["0", "1"]]
    assert captured == {
        "type": batch_type,
        "num_batches": 1,
        "epoch": expected_epoch,
    }
    assert builder.epoch == epoch
    assert OmegaConf.to_container(config.dataloader.train.iter_factory.batches) == (
        batch_config
    )


@pytest.mark.parametrize("flag", [True, False])
def test_multiple_iterator_is_rejected(flag):
    organizer = build_organizer(DUMMY_DATASET_TARGET)
    config = make_standard_dataloader_config()
    config.dataloader.train.multiple_iterator = flag
    builder = DataLoaderBuilder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    with pytest.raises(RuntimeError, match="multiple_iterator"):
        builder.build("train")


@pytest.mark.parametrize("rank", [0, 1])
def test_iter_factory_drops_tail_batches_for_ddp(monkeypatch, rank):
    import espnet3.components.data.dataloader as dl

    # 5 total batches -> for world_size=2, drop 1 tail batch, keep 4
    def _fake_build_batch_sampler(**kwargs):
        return [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]

    monkeypatch.setattr(dl, "build_batch_sampler", _fake_build_batch_sampler)
    monkeypatch.setattr(dl.torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(dl.torch.distributed, "get_rank", lambda: rank)

    config = OmegaConf.create(
        {
            "dataloader": {
                "train": {
                    "iter_factory": {
                        "_target_": (
                            "test.espnet3.components.data."
                            "test_dataloader_builder.DummyIterFactory"
                        ),
                        "batches": {"dummy": 1},
                    }
                }
            }
        }
    )

    organizer = build_organizer(DUMMY_DATASET_TARGET)
    builder = DataLoaderBuilder(
        dataset=organizer.train, config=config, collate_fn=None, num_device=2, epoch=0
    )
    iterator = builder.build("train")

    assert len(iterator) == 2
    assert all(batch[0] != 8 for batch in iterator)


@pytest.mark.parametrize("rank", [0, 1])
def test_category_num_batches_applies_per_rank_after_sharding(monkeypatch, rank):
    import espnet3.components.data.dataloader as dl

    # 4 batches -> 2 per rank; num_batches=1 keeps one batch on every rank
    def _fake_build_category_batch_sampler(**kwargs):
        return [["0", "1"], ["2", "3"], ["4", "5"], ["6", "7"]], kwargs

    monkeypatch.setattr(
        dl, "build_category_batch_sampler", _fake_build_category_batch_sampler
    )
    monkeypatch.setattr(dl.torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(dl.torch.distributed, "get_rank", lambda: rank)

    config = OmegaConf.create(
        {
            "dataloader": {
                "train": {
                    "iter_factory": {
                        "_target_": (
                            "test.espnet3.components.data."
                            "test_dataloader_builder.DummyIterFactory"
                        ),
                        "batches": {"type": "catbel", "num_batches": 1},
                    }
                }
            }
        }
    )

    organizer = build_organizer(DUMMY_DATASET_TARGET)
    builder = DataLoaderBuilder(
        dataset=organizer.train, config=config, collate_fn=None, num_device=2, epoch=0
    )

    assert list(builder.build("train")) == [[["0", "1"], ["2", "3"]][rank]]


# --- Multiple Iterator Mode (Sharded Dataset) ---


# Dummy sharded dataset that returns shard-specific samples
class DummyShardOnlyDataset(ShardedDataset):
    def __init__(self, shard_id: int = None):
        if shard_id is None:
            self.samples = []
        else:
            self.samples = [
                {"text": f"shard{shard_id}_sample0"},
                {"text": f"shard{shard_id}_sample1"},
            ]
        self.shard_id = shard_id

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    def shard(self, idx: int):
        return DummyShardOnlyDataset(idx)


@pytest.fixture
def dummy_multiple_iterator_dataset(tmp_path):
    # YAML-style instantiation config for 3 shards
    dataset_config = {
        "train": [
            {
                "name": "shard0",
                "data_src": DUMMY_SHARDED_DATA_SRC,
            },
        ],
        "valid": [
            {
                "name": "valid",
                "data_src": DUMMY_SHARDED_DATA_SRC,
            }
        ],
    }
    return OmegaConf.create(dataset_config)


def _first_shard_id(loader):
    batch = next(iter(loader))
    text = batch["text"][0] if isinstance(batch, dict) else batch[0]["text"]
    return text.split("_")[0]


def test_sharded_dataset_single_gpu_multiple_shards():
    organizer = build_organizer(
        DUMMY_SHARDED_DATASET_TARGET,
        dataset_kwargs={"total_shards": 2, "dist_world_size": 1},
    )
    config = make_standard_dataloader_config()
    config.dataloader.train.batch_size = 1
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    assert _collect_shard_ids(builder.build("train")) == {"shard0"}


def test_multiple_iterator_shard_initialization(dummy_multiple_iterator_dataset):
    organizer = DataOrganizer(
        train=dummy_multiple_iterator_dataset.train,
        valid=dummy_multiple_iterator_dataset.valid,
    )
    config = make_standard_dataloader_config()
    config.dataloader.train.batch_size = 1
    builder = DataLoaderBuilder(
        dataset=organizer.train,
        config=config,
        collate_fn=None,
        num_device=1,
        epoch=0,
    )
    loader = builder.build("train")
    shard_ids = _collect_shard_ids(loader)
    assert shard_ids == {"shard0"}


@pytest.mark.parametrize(
    "world_size,total_shards,rank,expected",
    [
        (2, 2, 0, {"shard0"}),
        (2, 2, 1, {"shard1"}),
        (2, 4, 0, {"shard0"}),
        (2, 4, 1, {"shard1"}),
    ],
)
def test_sharded_dataset_multi_gpu_assignment(
    monkeypatch,
    dummy_multiple_iterator_dataset,
    world_size,
    total_shards,
    rank,
    expected,
):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    organizer = DataOrganizer(
        train=dummy_multiple_iterator_dataset["train"],
        valid=dummy_multiple_iterator_dataset["valid"],
    )
    config = make_standard_dataloader_config()
    config.dataloader.train.batch_size = 1
    organizer.train.datasets[0].total_shards = total_shards
    organizer.train.datasets[0].dist_world_size = world_size
    builder = DataLoaderBuilder(
        organizer.train, config, collate_fn=None, num_device=world_size, epoch=0
    )
    loader = builder.build("train")
    shard_ids = _collect_shard_ids(loader)
    assert shard_ids == expected


def test_sharded_dataset_multi_gpu_rotates_with_epoch(monkeypatch):
    def _get_world_size():
        return 2

    def _get_rank():
        return 0

    monkeypatch.setattr(torch.distributed, "get_world_size", _get_world_size)
    monkeypatch.setattr(torch.distributed, "get_rank", _get_rank)

    organizer = build_organizer(
        DUMMY_SHARDED_DATASET_TARGET,
        dataset_kwargs={"total_shards": 4, "dist_world_size": 2},
    )
    config = make_standard_dataloader_config()
    config.dataloader.train.batch_size = 1

    builder_epoch0 = build_builder(
        organizer.train, config, collate_fn=None, num_device=2, epoch=0
    )
    first_epoch0 = _first_shard_id(builder_epoch0.build("train"))

    builder_epoch1 = build_builder(
        organizer.train, config, collate_fn=None, num_device=2, epoch=1
    )
    first_epoch1 = _first_shard_id(builder_epoch1.build("train"))

    assert first_epoch0 == "shard0"
    assert first_epoch1 == "shard2"


@pytest.mark.parametrize(
    "epoch,expected_rank0,expected_rank1",
    [
        (0, "shard0", "shard1"),
        (1, "shard2", "shard3"),
        (2, "shard0", "shard1"),
        (3, "shard2", "shard3"),
    ],
)
def test_sharded_dataset_multi_gpu_rotates_epochs_0_to_3(
    monkeypatch, epoch, expected_rank0, expected_rank1
):
    def _get_world_size():
        return 2

    monkeypatch.setattr(torch.distributed, "get_world_size", _get_world_size)

    organizer = build_organizer(
        DUMMY_SHARDED_DATASET_TARGET,
        dataset_kwargs={"total_shards": 4, "dist_world_size": 2},
    )
    config = make_standard_dataloader_config()
    config.dataloader.train.batch_size = 1

    def _first_shard_for_rank(rank):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
        builder = build_builder(
            organizer.train, config, collate_fn=None, num_device=2, epoch=epoch
        )
        return _first_shard_id(builder.build("train"))

    assert _first_shard_for_rank(0) == expected_rank0
    assert _first_shard_for_rank(1) == expected_rank1


@pytest.mark.parametrize("total_shards", [1, 3])
def test_sharded_dataset_invalid_shard_count(monkeypatch, total_shards):
    def _get_world_size():
        return 2

    def _get_rank():
        return 0

    monkeypatch.setattr(torch.distributed, "get_world_size", _get_world_size)
    monkeypatch.setattr(torch.distributed, "get_rank", _get_rank)

    organizer = build_organizer(
        DUMMY_SHARDED_DATASET_TARGET,
        dataset_kwargs={"total_shards": total_shards, "dist_world_size": 2},
    )
    config = make_standard_dataloader_config()
    config.dataloader.train.batch_size = 1
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=2, epoch=0
    )
    with pytest.raises(
        RuntimeError, match="total_shards must be divisible by world_size"
    ):
        builder.build("train")


def test_sharded_dataset_missing_shard_method():
    organizer = build_organizer(
        DUMMY_MISSING_SHARD_TARGET,
        dataset_kwargs={"total_shards": 2, "dist_world_size": 1},
    )
    config = make_standard_dataloader_config()
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    with pytest.raises(RuntimeError, match="shard\\(\\) is not implemented"):
        builder.build("train")


def test_sharded_dataset_world_size_mismatch(monkeypatch):
    def _get_world_size():
        return 2

    def _get_rank():
        return 0

    monkeypatch.setattr(torch.distributed, "get_world_size", _get_world_size)
    monkeypatch.setattr(torch.distributed, "get_rank", _get_rank)

    organizer = build_organizer(
        DUMMY_SHARDED_DATASET_TARGET,
        dataset_kwargs={"total_shards": 2, "dist_world_size": 1},
    )
    config = make_standard_dataloader_config()
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=2, epoch=0
    )
    with pytest.raises(RuntimeError, match="dist_world_size must match"):
        builder.build("train")


# --- DDP sharding of iter-factory batches ---


def _make_iter_factory_config():
    return OmegaConf.create(
        {
            "dataloader": {
                "train": {
                    "iter_factory": {
                        "_target_": (
                            "test.espnet3.components.data."
                            "test_dataloader_builder.DummyIterFactory"
                        ),
                        "batches": {"dummy": 1},
                    }
                }
            }
        }
    )


@pytest.mark.parametrize("rank, expected", [(0, [[0], [2]]), (1, [[1], [3]])])
def test_iter_factory_allows_batches_smaller_than_world_size(
    monkeypatch, rank, expected
):
    import espnet3.components.data.dataloader as dl

    # 4 single-utterance batches (as ChunkIterFactory emits); previously this
    # raised "batch-size must be equal or more than world_size"
    monkeypatch.setattr(dl, "build_batch_sampler", lambda **kw: [[0], [1], [2], [3]])
    monkeypatch.setattr(dl.torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(dl.torch.distributed, "get_rank", lambda: rank)

    organizer = build_organizer(DUMMY_DATASET_TARGET)
    builder = build_builder(
        organizer.train,
        _make_iter_factory_config(),
        collate_fn=None,
        num_device=2,
        epoch=0,
    )
    iterator = builder.build("train")
    assert list(iterator) == expected


def test_iter_factory_returns_base_iterator_without_distributed(monkeypatch):
    import espnet3.components.data.dataloader as dl

    monkeypatch.setattr(dl, "build_batch_sampler", lambda **kw: [[0, 1], [2, 3]])

    organizer = build_organizer(DUMMY_DATASET_TARGET)
    builder = build_builder(
        organizer.train,
        _make_iter_factory_config(),
        collate_fn=None,
        num_device=1,
        epoch=0,
    )
    iterator = builder.build("train")
    assert isinstance(iterator, EpochSyncIterator)
    assert len(iterator) == 2
    assert list(iterator) == [[0, 1], [2, 3]]


def test_iter_factory_syncs_iterator_when_distributed_initialized(monkeypatch):
    import espnet3.components.data.dataloader as dl
    import espnet3.components.data.epoch_sync_iterator as epoch_sync_iterator_module

    monkeypatch.setattr(
        dl, "build_batch_sampler", lambda **kw: [[0, 1], [2, 3], [4, 5], [6, 7]]
    )
    monkeypatch.setattr(dl.torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(dl.torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(
        epoch_sync_iterator_module.torch.distributed, "is_available", lambda: True
    )
    monkeypatch.setattr(
        epoch_sync_iterator_module.torch.distributed, "is_initialized", lambda: True
    )
    monkeypatch.setattr(
        epoch_sync_iterator_module.torch.distributed, "get_backend", lambda: "gloo"
    )
    monkeypatch.setattr(
        epoch_sync_iterator_module.torch.distributed,
        "all_reduce",
        lambda tensor, op=None: None,
    )

    organizer = build_organizer(DUMMY_DATASET_TARGET)
    builder = build_builder(
        organizer.train,
        _make_iter_factory_config(),
        collate_fn=None,
        num_device=2,
        epoch=0,
    )
    iterator = builder.build("train")
    assert isinstance(iterator, EpochSyncIterator)
    assert list(iterator) == [[0, 1], [4, 5]]


class GeneratorIterFactory:
    """Iter factory whose ``build_iter`` is a generator function.

    Mirrors espnet2's ``ChunkIterFactory``, which yields batches rather than
    returning a re-iterable container. ``DummyIterFactory`` returns a list, so
    it cannot catch single-use iterator bugs.
    """

    def __init__(self, dataset, batches, **kwargs):
        self.dataset = dataset
        self.batches = list(batches)

    def build_iter(self, epoch, shuffle=False):
        yield from self.batches


def _make_generator_iter_factory_config():
    return OmegaConf.create(
        {
            "dataloader": {
                "train": {
                    "iter_factory": {
                        "_target_": (
                            "test.espnet3.components.data."
                            "test_dataloader_builder.GeneratorIterFactory"
                        ),
                        "batches": {"dummy": 1},
                    }
                }
            }
        }
    )


def test_generator_iter_factory_loader_yields_a_full_pass_each_iteration(monkeypatch):
    """Lightning calls iter() on the train loader more than once per epoch.

    With a generator-based iter factory the second pass used to be empty, which
    silently emptied every epoch after the first.
    """
    import espnet3.components.data.dataloader as dl

    monkeypatch.setattr(dl, "build_batch_sampler", lambda **kw: [[0, 1], [2, 3]])

    organizer = build_organizer(DUMMY_DATASET_TARGET)
    builder = build_builder(
        organizer.train,
        _make_generator_iter_factory_config(),
        collate_fn=None,
        num_device=1,
        epoch=0,
    )
    iterator = builder.build("train")

    assert list(iterator) == [[0, 1], [2, 3]]
    assert list(iterator) == [[0, 1], [2, 3]]


class EpochRecordingIterFactory:
    """Records the epoch value ``build_iter`` is called with."""

    epochs_seen = []

    def __init__(self, dataset, batches, **kwargs):
        self.batches = list(batches)

    def build_iter(self, epoch, shuffle=False):
        type(self).epochs_seen.append(epoch)
        return list(self.batches)


def test_build_iter_receives_espnet2_one_based_epoch(monkeypatch):
    """Give espnet2 factories the 1-based epoch they assume.

    espnet2's trainer loops from epoch 1 while Lightning's current_epoch is
    0-based; without translation, epoch 0 seeds espnet2 with RandomState(-1).
    """
    import espnet3.components.data.dataloader as dl

    monkeypatch.setattr(dl, "build_batch_sampler", lambda **kw: [[0], [1]])
    EpochRecordingIterFactory.epochs_seen = []

    organizer = build_organizer(DUMMY_DATASET_TARGET)
    config = OmegaConf.create(
        {
            "dataloader": {
                "train": {
                    "iter_factory": {
                        "_target_": (
                            "test.espnet3.components.data."
                            "test_dataloader_builder.EpochRecordingIterFactory"
                        ),
                        "batches": {"dummy": 1},
                    }
                }
            }
        }
    )
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    iterator = builder.build("train")
    list(iterator)

    # The builder may build more than one pass (length probe + iteration);
    # every one of them must carry the 1-based epoch.
    assert EpochRecordingIterFactory.epochs_seen
    assert set(EpochRecordingIterFactory.epochs_seen) == {1}


def test_epoch0_with_shuffle_and_num_iters_per_epoch_does_not_crash(monkeypatch):
    """Epoch 0 must not crash when shuffle and num_iters_per_epoch are set.

    The real SequenceIterFactory used to raise ``ValueError: Seed must be
    between 0 and 2**32 - 1`` at Lightning epoch 0 via
    RandomState(real_epoch - 1 + seed) = RandomState(-1); the shipped codec
    recipe config has exactly this shape.
    """
    import espnet3.components.data.dataloader as dl

    monkeypatch.setattr(dl, "build_batch_sampler", lambda **kw: [[0], [1], [2]])

    organizer = build_organizer(DUMMY_DATASET_TARGET)
    config = OmegaConf.create(
        {
            "dataloader": {
                "train": {
                    "iter_factory": {
                        "_target_": (
                            "espnet2.iterators.sequence_iter_factory."
                            "SequenceIterFactory"
                        ),
                        "num_iters_per_epoch": 2,
                        "shuffle": True,
                        "batches": {"dummy": 1},
                    }
                }
            }
        }
    )
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    iterator = builder.build("train")

    assert len(list(iterator)) == 2


def test_shard_wrapper_without_shard_method_is_rejected():
    """A wrapper whose inner dataset is sharded must itself expose shard()."""
    from types import SimpleNamespace

    inner = SimpleNamespace(total_shards=2, shard=lambda idx: None, dist_world_size=1)
    wrapper = SimpleNamespace(datasets=[inner])  # no shard() on the wrapper
    builder = build_builder(wrapper, DictConfig({}), None, num_device=1, epoch=0)
    with pytest.raises(RuntimeError, match="Dataset does not expose shard"):
        builder._maybe_shard_dataset(wrapper)


def test_missing_dist_world_size_is_rejected():
    """A sharded dataset without dist_world_size cannot be shard-scheduled."""
    from types import SimpleNamespace

    inner = SimpleNamespace(total_shards=2, shard=lambda idx: None)
    wrapper = SimpleNamespace(datasets=[inner], shard=lambda idx: None)
    builder = build_builder(wrapper, DictConfig({}), None, num_device=1, epoch=0)
    with pytest.raises(RuntimeError, match="requires dist_world_size"):
        builder._maybe_shard_dataset(wrapper)


def test_non_positive_dist_world_size_is_rejected():
    """dist_world_size must be a positive integer."""
    organizer = build_organizer(
        DUMMY_SHARDED_DATASET_TARGET,
        dataset_kwargs={"total_shards": 2, "dist_world_size": 0},
    )
    config = make_standard_dataloader_config()
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    with pytest.raises(RuntimeError, match="dist_world_size must be an integer"):
        builder.build("train")


def test_non_integer_total_shards_is_rejected():
    """total_shards must be an integer, not a numeric string."""
    organizer = build_organizer(
        DUMMY_SHARDED_DATASET_TARGET,
        dataset_kwargs={"total_shards": "2", "dist_world_size": 1},
    )
    config = make_standard_dataloader_config()
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    with pytest.raises(RuntimeError, match="total_shards must be an integer"):
        builder.build("train")


def test_multiple_iter_factory_in_plain_dict_config_is_rejected():
    """The MultipleIterFactory guard also reads a plain-dict iter_factory."""
    from types import SimpleNamespace

    train_cfg = SimpleNamespace(
        iter_factory={
            "_target_": "espnet2.iterators.multiple_iter_factory.MultipleIterFactory"
        }
    )
    config = SimpleNamespace(dataloader=SimpleNamespace(train=train_cfg))
    organizer = build_organizer(DUMMY_DATASET_TARGET)
    builder = build_builder(
        organizer.train, config, collate_fn=None, num_device=1, epoch=0
    )
    with pytest.raises(RuntimeError, match="MultipleIterFactory is not supported"):
        builder.build("train")


def test_build_iter_factory_defaults_to_the_builder_dataset(monkeypatch):
    """_build_iter_factory falls back to the builder's own dataset."""
    import espnet3.components.data.dataloader as dl

    monkeypatch.setattr(dl, "build_batch_sampler", lambda **kw: [[0], [1]])
    organizer = build_organizer(DUMMY_DATASET_TARGET)
    builder = build_builder(
        organizer.train,
        _make_generator_iter_factory_config(),
        collate_fn=None,
        num_device=1,
        epoch=0,
    )
    factory_config = {
        "_target_": (
            "test.espnet3.components.data."
            "test_dataloader_builder.GeneratorIterFactory"
        ),
        "batches": {"dummy": 1},
    }
    loader = builder._build_iter_factory(factory_config)  # dataset=None path
    assert list(loader) == [[0], [1]]


class BatchRecordingIterFactory:
    """Keeps the ``batches`` object it was constructed with."""

    received = None
    received_dataset = None

    def __init__(self, dataset, batches, **kwargs):
        type(self).received = batches
        type(self).received_dataset = dataset

    def build_iter(self, epoch, shuffle=False):
        return list(type(self).received)


@pytest.mark.parametrize("configured_args", [None, [None]])
def test_iter_factory_receives_the_batch_list_unconverted(monkeypatch, configured_args):
    """The batch list reaches the factory as is, not as OmegaConf nodes.

    Passed through ``instantiate``, every batch and key becomes an OmegaConf
    node: millions of objects on a large corpus, rebuilt and dropped as cyclic
    garbage every epoch. A configured ``_args_`` (a dataset placeholder) is
    replaced by the runtime dataset.
    """
    import espnet3.components.data.dataloader as dl

    batches = [(0, 1), (2, 3)]
    monkeypatch.setattr(dl, "build_batch_sampler", lambda **kw: batches)
    organizer = build_organizer(DUMMY_DATASET_TARGET)
    builder = build_builder(
        organizer.train,
        _make_generator_iter_factory_config(),
        collate_fn=None,
        num_device=1,
        epoch=0,
    )
    factory_config = {
        "_target_": f"{__name__}.BatchRecordingIterFactory",
        "batches": {"dummy": 1},
    }
    if configured_args is not None:
        factory_config["_args_"] = configured_args
    loader = builder._build_iter_factory(factory_config)

    assert BatchRecordingIterFactory.received_dataset is organizer.train
    assert BatchRecordingIterFactory.received is batches
    assert list(loader) == [(0, 1), (2, 3)]


# --- per-mode `dataloader.<mode>.batch_sampler` ---------------------------


class EvenOddBatches:
    """A batch sampler taking `(sampler, batch_size, drop_last, dataset)`."""

    def __init__(self, sampler, batch_size, drop_last, dataset):
        self.sampler = sampler
        self.batches = [
            list(range(start, len(dataset), 2))[:batch_size] for start in (0, 1)
        ]
        self.drop_last = drop_last

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def _mode_batch_sampler_loader(mode_config, top_level=None):
    from espnet3.components.data.dataset import CombinedDataset

    dataset = CombinedDataset(
        datasets=[[{"value": index} for index in range(10)]],
        transforms=[(None, None)],
    )
    # Top-level `sampler`/`batch_sampler` sit at the config root, next to
    # `dataloader`, as in `make_standard_dataloader_config`.
    config = OmegaConf.create(
        {**(top_level or {}), "dataloader": {"train": mode_config}}
    )
    return DataLoaderBuilder(dataset, config, None, 1, epoch=0).build("train")


def _even_odd_mode_config(**overrides):
    return {
        "iter_factory": None,
        "batch_size": 3,
        "shuffle": True,
        "drop_last": True,
        "batch_sampler": {"_target_": f"{__name__}.EvenOddBatches"},
        **overrides,
    }


def test_mode_batch_sampler_gets_the_batch_size_and_owns_the_order():
    loader = _mode_batch_sampler_loader(_even_odd_mode_config())
    assert loader.batch_sampler.drop_last is True
    assert isinstance(loader.batch_sampler.sampler, torch.utils.data.RandomSampler)
    assert [batch["value"].tolist() for batch in loader] == [[0, 2, 4], [1, 3, 5]]


def test_mode_batch_sampler_wraps_a_sequential_sampler_without_shuffle():
    loader = _mode_batch_sampler_loader(_even_odd_mode_config(shuffle=False))
    assert isinstance(loader.batch_sampler.sampler, torch.utils.data.SequentialSampler)


def test_mode_batch_sampler_rejects_a_top_level_batch_sampler():
    top_level = {"batch_sampler": {"_target_": DUMMY_BATCH_SAMPLER_TARGET}}
    with pytest.raises(ValueError, match="cannot be combined"):
        _mode_batch_sampler_loader(_even_odd_mode_config(), top_level=top_level)


def test_mode_batch_sampler_rejects_an_iter_factory():
    mode_config = _even_odd_mode_config(
        iter_factory={"_target_": f"{__name__}.DummyIterFactory"}
    )
    with pytest.raises(ValueError, match="standard DataLoader only"):
        _mode_batch_sampler_loader(mode_config)


# -------- lengths_from_dataset --------


class LengthDataset:
    """Integer-indexed dataset that reports its own item lengths."""

    def __init__(self, lengths):
        """Store one length per item."""
        self.lengths = list(lengths)

    def __len__(self):
        """Return the number of items."""
        return len(self.lengths)

    def __getitem__(self, idx):
        """Return a zero waveform of the item's length."""
        if not 0 <= int(idx) < len(self.lengths):
            raise IndexError(idx)
        return {"audio": np.zeros(int(self.lengths[idx]), dtype=np.float32)}

    def get_item_lengths(self):
        """Return every item's length."""
        return np.asarray(self.lengths)


def collate_uids(batch):
    """Collate ``(uid, item)`` pairs to their uids."""
    return [uid for uid, _ in batch]


def _length_combined(dataset):
    """Wrap ``dataset`` in a CombinedDataset that yields ``(uid, item)``."""
    from espnet3.components.data.dataset import CombinedDataset

    combined = CombinedDataset([dataset], [(None, None)], use_espnet_preprocessor=False)
    combined.use_espnet_collator = True  # items come as (uid, item)
    return combined


def _lengths_iter_config(batch_bins, collate="collate_uids"):
    """Return a numel iter_factory config with lengths_from_dataset."""
    return OmegaConf.create(
        {
            "dataloader": {
                "train": {
                    "iter_factory": {
                        "_target_": (
                            "espnet2.iterators.sequence_iter_factory."
                            "SequenceIterFactory"
                        ),
                        "shuffle": False,
                        "collate_fn": {
                            "_target_": (
                                "test.espnet3.components.data."
                                f"test_dataloader_builder.{collate}"
                            ),
                            "_partial_": True,
                        },
                        "batches": {
                            "type": "numel",
                            "lengths_from_dataset": True,
                            "shape_files": [],
                            "batch_size": 1,
                            "batch_bins": batch_bins,
                        },
                    }
                }
            }
        }
    )


def test_builder_batches_from_lengths():
    """Batches are planned from get_item_lengths() without shape files."""
    lengths = [2000 * (i + 1) for i in range(0, 12, 2)]  # 2000 ... 22000
    builder = build_builder(
        _length_combined(LengthDataset(lengths)),
        _lengths_iter_config(max(lengths) * 2),
        collate_fn=None,
        num_device=1,
        epoch=0,
    )
    batches = list(builder.build("train"))
    assert [len(batch) for batch in batches] == [4, 2]
    seen = sorted(int(u) for batch in batches for u in batch)
    assert seen == list(range(len(lengths)))


@pytest.mark.parametrize(
    "lengths, match",
    [([1.5, 2.0, 3.0], "integer item lengths"), (None, "returned 2 lengths")],
)
def test_write_lengths_as_shape_file_rejects_bad_lengths(lengths, match):
    """Fractional lengths, or a count that differs from len(), are errors."""
    from espnet3.components.data.dataloader import _write_lengths_as_shape_file

    dataset = LengthDataset(lengths or [1, 2, 3])
    if lengths is None:
        dataset.get_item_lengths = lambda: np.asarray([1, 2])
    with pytest.raises(RuntimeError, match=match):
        with _write_lengths_as_shape_file(_length_combined(dataset)):
            pass


def test_write_lengths_as_shape_file_accepts_integral_floats():
    """Float lengths with integer values (e.g. from SQL) are kept as is."""
    from espnet3.components.data.dataloader import _write_lengths_as_shape_file

    combined = _length_combined(LengthDataset([1.0, 20.0]))
    with _write_lengths_as_shape_file(combined) as path:
        assert open(path).read().splitlines() == ["0 1", "1 20"]


def test_builder_empty_dataset_has_no_batches():
    """An empty (rank-local) dataset plans no batches instead of failing."""
    combined = _length_combined(LengthDataset([]))
    assert combined._string_index_mode  # dataset[0] fails on an empty dataset
    builder = build_builder(
        combined, _lengths_iter_config(100), collate_fn=None, num_device=1, epoch=0
    )
    assert list(builder.build("train")) == []


def test_dataset_shape_file_lists_lengths_by_index():
    """The temporary shape file lists each item's length by combined index."""
    from espnet3.components.data.dataloader import _write_lengths_as_shape_file

    combined = _length_combined(LengthDataset([4, 2, 9]))
    with _write_lengths_as_shape_file(combined) as path:
        assert open(path).read().splitlines() == ["0 4", "1 2", "2 9"]


def test_lengths_from_dataset_rejects_shape_files():
    """shape_files cannot be combined with lengths_from_dataset."""
    config = _lengths_iter_config(100)
    config.dataloader.train.iter_factory.batches.shape_files = ["feats_shape"]
    builder = build_builder(
        _length_combined(LengthDataset([1, 2])),
        config,
        collate_fn=None,
        num_device=1,
        epoch=0,
    )
    with pytest.raises(ValueError, match="shape_files must be empty"):
        builder.build("train")


class LengthShardedDataset(ShardedDataset):
    """Items with lengths and texts, sharded by index modulo total_shards."""

    def __init__(self, lengths, names=None, total_shards=2, dist_world_size=2):
        """Store one length and one text per item."""
        self.lengths = list(lengths)
        self.names = names or [f"item{i}" for i in range(len(self.lengths))]
        self.total_shards = total_shards
        self.dist_world_size = dist_world_size

    def __len__(self):
        """Return the number of items."""
        return len(self.lengths)

    def __getitem__(self, idx):
        """Return a zero waveform and the item's text."""
        if not 0 <= int(idx) < len(self.lengths):
            raise IndexError(idx)
        return {
            "audio": np.zeros(int(self.lengths[idx]), dtype=np.float32),
            "text": self.names[idx],
        }

    def get_item_lengths(self):
        """Return every item's length."""
        return np.asarray(self.lengths)

    def shard(self, idx):
        """Return the items whose index is ``idx`` modulo ``total_shards``."""
        keep = range(idx, len(self.lengths), self.total_shards)
        return LengthShardedDataset(
            [self.lengths[i] for i in keep],
            [self.names[i] for i in keep],
            self.total_shards,
            self.dist_world_size,
        )


def collate_texts(batch):
    """Collate ``(uid, item)`` pairs to the items' texts."""
    return [item["text"] for _, item in batch]


def _fake_world(monkeypatch, rank, world_size=2, other_count=None):
    """Pretend to run as ``rank`` of ``world_size``; other ranks have N batches."""
    import espnet3.components.data.dataloader as dl

    monkeypatch.setattr(dl.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(dl.torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(dl.torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(dl.torch.distributed, "get_backend", lambda: "gloo")

    def all_reduce(tensor, op=None):
        # Batch-count equalization reduces [count, -count]: take the MIN
        # with another rank's [n, -n]. Other reductions (e.g. the epoch
        # iterator's step count) see every rank agree.
        if other_count is None or tensor.numel() != 2:
            return
        tensor[0] = min(int(tensor[0]), other_count)
        tensor[1] = min(int(tensor[1]), -other_count)

    monkeypatch.setattr(dl.torch.distributed, "all_reduce", all_reduce)


def _build_sharded(rank, num_device=2):
    """Build the train loader of six items sharded two ways, one per batch."""
    builder = build_builder(
        _length_combined(LengthShardedDataset([5] * 6)),
        _lengths_iter_config(1, collate="collate_texts"),
        collate_fn=None,
        num_device=num_device,
        epoch=0,
    )
    return builder, list(builder.build("train"))


@pytest.mark.parametrize("rank", [0, 1])
def test_rank_shards_are_not_strided(monkeypatch, rank):
    """Each rank batches its own shard and keeps the other ranks' count."""
    _fake_world(monkeypatch, rank, other_count=2)
    builder, batches = _build_sharded(rank)
    assert builder._rank_sharded
    texts = [text for batch in batches for text in batch]
    # The shard has 3 one-item batches; 2 are kept, all from this shard.
    assert len(batches) == 2
    assert set(texts) <= {f"item{i}" for i in range(rank, 6, 2)}


def test_rank_shards_warn_when_many_batches_dropped(monkeypatch, caplog):
    """Dropping more than 10% of a rank's batches is logged as a warning."""
    _fake_world(monkeypatch, 0, other_count=1)
    with caplog.at_level("WARNING"):
        _, batches = _build_sharded(0)
    assert len(batches) == 1
    assert "66.7% dropped" in caplog.text


def test_rank_shards_empty_rank_raises(monkeypatch):
    """A rank with no batches while others have some fails on every rank."""
    _fake_world(monkeypatch, 0, other_count=0)
    with pytest.raises(RuntimeError, match="a rank has no batches"):
        _build_sharded(0)


@pytest.mark.parametrize("rank", [0, 1])
def test_one_device_per_node_strides_batches(monkeypatch, rank):
    """num_device: 1 on several nodes still splits batches across ranks."""
    _fake_world(monkeypatch, rank)
    builder = build_builder(
        _length_combined(LengthDataset([5] * 6)),
        _lengths_iter_config(1),
        collate_fn=None,
        num_device=1,
        epoch=0,
    )
    assert builder._get_world_info() == (rank, 2)
    uids = [int(u) for batch in builder.build("train") for u in batch]
    assert len(uids) == 3 and all(u % 2 == rank for u in uids)


def test_lengths_from_dataset_rejects_category_batches():
    """lengths_from_dataset cannot be combined with a category batch type."""
    from espnet3.components.data.dataloader import CATEGORY_BATCH_TYPES

    config = _lengths_iter_config(100)
    config.dataloader.train.iter_factory.batches.type = sorted(CATEGORY_BATCH_TYPES)[0]
    builder = build_builder(
        _length_combined(LengthDataset([1, 2])),
        config,
        collate_fn=None,
        num_device=1,
        epoch=0,
    )
    with pytest.raises(ValueError, match="category batch type"):
        builder.build("train")
