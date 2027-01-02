"""DataLoader builder for ESPnet3 trainer."""

import copy
import hashlib
import logging
import os
import tempfile
from contextlib import contextmanager
from functools import partial

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from espnet2.samplers.build_batch_sampler import (
    CATEGORY_BATCH_TYPES,
    build_batch_sampler,
    build_category_batch_sampler,
)
from espnet3.components.data.epoch_sync_iterator import EpochSyncIterator
from espnet3.utils.logging_utils import _dump_attrs, build_qualified_name

logger = logging.getLogger(__name__)
_LOGGED_DISTRIBUTED_BATCHES: set[str] = set()


@contextmanager
def _write_lengths_as_shape_file(dataset):
    """Yield a temporary shape file holding the dataset's own item lengths.

    Not a statistics pass: each wrapped dataset returns its lengths from
    ``get_item_lengths()`` (an omniio dump records them in its metadata).
    ESPnet2's batch samplers only read lengths from shape files, so they are
    handed over through a temporary file, keyed by ``CombinedDataset``'s
    integer indices. Yields ``None`` for an empty dataset (e.g. an empty
    rank-local shard), which has nothing to batch.

    Raises:
        RuntimeError: If the dataset is string-keyed, or a wrapped dataset
            has no ``get_item_lengths()``, returns a
            different number of lengths than it has items, or returns
            non-integer lengths.
    """
    if len(dataset) == 0:
        logger.warning("lengths_from_dataset: the dataset is empty; no batches.")
        yield None
        return
    if getattr(dataset, "_string_index_mode", False):
        raise RuntimeError(
            "lengths_from_dataset needs integer-indexed datasets; "
            "string-keyed datasets must use shape_files."
        )
    lengths = []
    for d in getattr(dataset, "datasets", [dataset]):
        if not hasattr(d, "get_item_lengths"):
            raise RuntimeError(
                f"lengths_from_dataset is set but {type(d).__name__} has no "
                "get_item_lengths()."
            )
        d_lengths = np.asarray(d.get_item_lengths())
        if d_lengths.shape != (len(d),):
            raise RuntimeError(
                f"{type(d).__name__}.get_item_lengths() returned {d_lengths.size} "
                f"lengths for {len(d)} items."
            )
        lengths.append(d_lengths)
    lengths = np.concatenate(lengths)
    # The numel sampler counts integer units (samples, frames, ...);
    # int() would silently truncate seconds or other fractions.
    if lengths.dtype.kind not in "iu" and not np.all(np.mod(lengths, 1) == 0):
        raise RuntimeError(
            "lengths_from_dataset needs integer item lengths (e.g. samples or "
            f"frames), got dtype {lengths.dtype}."
        )
    fd, path = tempfile.mkstemp(prefix="espnet3_shape_", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.writelines(f"{uid} {int(n)}\n" for uid, n in enumerate(lengths))
        yield path
    finally:
        os.unlink(path)


_LOGGED_DATALOADER: set[str] = set()


def log_dataloader(logger: logging.Logger, loader, label: str) -> None:
    """Log dataloader/iterator details once per process."""
    # Log once per label (e.g., train/valid) in the process.
    if label in _LOGGED_DATALOADER:
        return
    _LOGGED_DATALOADER.add(label)

    logger.log(
        logging.INFO,
        "DataLoader[%s] class: %s",
        label,
        build_qualified_name(loader),
        stacklevel=2,
    )
    _dump_attrs(
        logger,
        loader,
        indent="  ",
        depth=0,
        max_depth=2,
        seen=set(),
    )


class DataLoaderBuilder:
    """Builder class for constructing training and validation DataLoaders in ESPnet3.

    This class provides a unified interface for setting up PyTorch or ESPnet-specific
    DataLoaders based on the configuration. It supports advanced features such as:

    - Custom collate functions (e.g., CommonCollateFn)
    - Sequence-based batch sampling with batch_bins or batch_size
    - Dynamic handling of DDP-compatible iteration strategies

    Set `dataloader.<mode>.batch_distribution` to `per_gpu` (the default)
    to distribute complete batches, or `global` to split each supplied batch
    across ranks. Global mode requires unsharded datasets and at least one
    sample per rank in every batch. Factories that regenerate batches must
    preserve the distribution when doing so. For CategoryIterFactory, set
    `sampler_args.distributed: true` for multi-rank global batching.

    Typically used by ESPnetLightningModule to instantiate training and validation
    DataLoaders with consistent behavior across single-GPU, multi-GPU, and distributed
    training.

    Args:
        dataset (torch.utils.data.Dataset): Dataset instance wrapped by DataLoader.
        config (DictConfig): Full training configuration (e.g., from OmegaConf).
        collate_fn (Callable): Function to collate individual samples into mini-batches.
        num_device (int): Number of devices in use (e.g., GPUs or nodes).
        epoch (int): Current epoch number. Used to reseed samplers deterministically.

    Example:
        .. code-block:: python

            builder = DataLoaderBuilder(
                dataset=train_dataset,
                config=config,
                collate_fn=collate_fn,
                num_device=4,
                epoch=3,
            )
            train_loader = builder.build(mode="train")
    """

    def __init__(self, dataset, config, collate_fn, num_device: int, epoch: int):
        """Initialize DataLoaderBuilder object."""
        self.dataset = dataset
        self.config = config
        self.collate_fn = collate_fn
        self.num_device = num_device
        self.epoch = epoch
        # Set by _maybe_shard_dataset when this rank got its own shard.
        self._rank_sharded = False

    def _get_world_info(self):
        """Return ``(rank, world_size)`` of the initialized process group.

        Uses the process group when ``num_device > 1`` or one is initialized,
        so with ``num_device: 1`` across several nodes (one GPU per node)
        shard selection and per-GPU batch striding both see the real world
        size; ``(0, 1)`` otherwise.
        """
        if self.num_device > 1 or (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()
        else:
            world_size = 1
            rank = 0
        return rank, world_size

    def _maybe_shard_dataset(self, dataset):
        """Return one epoch/rank-specific shard when shard metadata is present.

        `dataset` is expected to be a `CombinedDataset`, so shard metadata is
        read from the first wrapped dataset while the actual `shard()` call is
        dispatched through `CombinedDataset`.

        Sharded datasets must define:
        - `total_shards`: Total shard count across the full dataset.
        - `dist_world_size`: Distributed world size used by the shard rotation.

        This helper validates that `dist_world_size` matches the runtime
        distributed world size before selecting one shard for the current
        `(epoch, rank)` pair.
        """
        # DataOrganizer provides CombinedDataset, so shard metadata lives on the
        # wrapped datasets, while shard() is exposed by CombinedDataset itself.
        first_dataset = dataset.datasets[0]
        total_shards = getattr(first_dataset, "total_shards", None)
        if total_shards is None:
            return dataset

        if not hasattr(first_dataset, "shard"):
            raise RuntimeError("total_shards is set but shard() is not implemented.")
        if not hasattr(dataset, "shard"):
            raise RuntimeError("Dataset does not expose shard().")

        dist_world_size = getattr(first_dataset, "dist_world_size", None)
        if dist_world_size is None:
            raise RuntimeError(
                "ShardedDataset requires dist_world_size to be set when used "
                "with DataLoaderBuilder."
            )
        if not isinstance(dist_world_size, int) or dist_world_size < 1:
            raise RuntimeError("dist_world_size must be an integer >= 1.")
        rank, runtime_world_size = self._get_world_info()
        if dist_world_size != runtime_world_size:
            raise RuntimeError(
                "dist_world_size must match the distributed world_size "
                f"(configured {dist_world_size}, got {runtime_world_size})."
            )
        if not isinstance(total_shards, int) or total_shards < 1:
            raise RuntimeError("total_shards must be an integer >= 1.")
        if total_shards % runtime_world_size != 0:
            raise RuntimeError(
                "total_shards must be divisible by world_size for sharded training."
            )

        shard_idx = ((self.epoch * runtime_world_size) + rank) % total_shards
        self._rank_sharded = True
        return dataset.shard(shard_idx)

    def _equalize_rank_batches(self, batches, mode):
        """Keep the same number of batches on every rank, dropping at random.

        Used when every rank batches its own shard of the data: shards differ
        in size, and DDP hangs when ranks run different numbers of steps. The
        dropped batches change every epoch, so no item is always left out,
        but each epoch covers less data the more the shards differ: sharding
        by a coarse column (e.g. speaker) drops far more than sharding by ID.
        A warning is logged when a rank drops more than 10% of its batches.

        Raises:
            RuntimeError: On every rank, if some rank has no batches while
                others do; training would otherwise run no steps silently.
        """
        if not torch.distributed.is_initialized():
            return batches
        # One all_reduce gives the min and (negated) max batch count.
        counts = torch.tensor(
            [len(batches), -len(batches)], device=self._get_collective_device()
        )
        torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.MIN)
        keep, most = int(counts[0].item()), -int(counts[1].item())
        if keep == 0 and most > 0:
            raise RuntimeError(
                f"[{mode}] a rank has no batches in its shard while another has "
                f"{most}, so every rank would run no steps. Use fewer shards "
                "or GPUs, or shard by a finer column (shard_by)."
            )
        if keep == len(batches):
            return batches
        dropped = 1 - keep / len(batches)
        log = logger.warning if dropped > 0.1 else logger.info
        log(
            "[%s] rank-local batches: keeping %d of %d (%.1f%% dropped) to "
            "match other ranks",
            mode,
            keep,
            len(batches),
            100 * dropped,
        )
        rng = np.random.default_rng(
            [self.epoch, torch.distributed.get_rank(), len(batches)]
        )
        kept = np.sort(rng.choice(len(batches), size=keep, replace=False))
        return [batches[i] for i in kept]

    @staticmethod
    def _get_collective_device():
        """Return the device collectives must use for the current backend."""
        backend = torch.distributed.get_backend()
        if backend == "nccl" and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def build(self, mode: str):
        """Build and return a DataLoader for the specified mode ("train" or "valid").

        This method supports two modes of operation depending on the configuration:
        (1) **ESPnet-style iterator**: Custom sampling and iteration logic.
        (2) **Standard PyTorch DataLoader**: Simpler use-case with fixed batch size.

        The selection depends on whether `config.dataloader.<mode>.iter_factory` is
        defined.

        Args:
            mode (str): One of {"train", "valid"} indicating which dataloader to build.

        Returns:
            torch.utils.data.DataLoader: Configured DataLoader instance for training or
                validation.

        Config-driven branching logic:
            Case 1: ESPnet SequenceIterFactory is used
            Example config:
            ```
            dataloader:
            train:
                iter_factory:
                _target_: espnet2.iterators.sequence_iter_factory.SequenceIterFactory
                shuffle: true
                collate_fn: ${dataloader.collate_fn}
                batches:
                    _target_: espnet2.samplers.build_batch_sampler.build_batch_sampler
                    type: numel
                    shape_files:
                    batch_bins: 4000000
                    min_batch_size: 2
            ```

            Case 2: Standard PyTorch DataLoader is used
            Example config:
            ```
            dataloader:
            train:
              iter_factory: # Set iter_factory to None
              batch_size: 4
              num_workers: 2
              shuffle: true
            ```

        Raises:
            ValueError: If batch_distribution is not per_gpu or global, or if a
                per-mode `batch_sampler` is combined with an `iter_factory` or
                with a top-level `sampler`/`batch_sampler`.
            RuntimeError: If global batching cannot preserve the shared batch plan.

        Examples:
            Set `config.dataloader.train.batch_distribution = "global"` and
            use an iter_factory to split the sampler's batches across ranks.
            Omitting the setting preserves complete per-GPU batches.
        """
        mode_config = getattr(self.config.dataloader, mode, DictConfig({}))

        config = copy.copy(mode_config)
        batch_distribution = getattr(config, "batch_distribution", "per_gpu")
        if batch_distribution not in ("per_gpu", "global"):
            raise ValueError(
                "batch_distribution must be 'per_gpu' or 'global', "
                f"got {batch_distribution!r}."
            )
        if hasattr(config, "multiple_iterator"):
            raise RuntimeError(
                "ESPnet3 does not support multiple_iterator. "
                "If you need sharding, select a shard explicitly "
                "(e.g., point the dataset/shape files to split.*) "
                "and use a standard iter_factory."
            )
        target = None
        if config.iter_factory is not None:
            target = getattr(config.iter_factory, "_target_", None)
            if target is None and isinstance(config.iter_factory, dict):
                target = config.iter_factory.get("_target_")
        if target is not None and "MultipleIterFactory" in target:
            raise RuntimeError(
                "MultipleIterFactory is not supported in ESPnet3. "
                "Use a standard iter_factory (Sequence/Chunk/Category*) and "
                "select a single shard explicitly if needed."
            )
        if batch_distribution == "global":
            if config.iter_factory is None:
                raise RuntimeError(
                    "batch_distribution='global' requires an iter_factory "
                    "with a shared batch plan; standard DataLoader is not supported."
                )
            if getattr(config.iter_factory, "shuffle_within_batch", False):
                raise RuntimeError(
                    "batch_distribution='global' does not support "
                    "shuffle_within_batch=True, which regroups rank-local samples."
                )
            if any(
                getattr(dataset, "total_shards", None) not in (None, 1)
                for dataset in self.dataset.datasets
            ):
                raise RuntimeError(
                    "batch_distribution='global' requires the same unsharded "
                    "dataset on every rank; total_shards must not exceed 1."
                )
            num_nodes = getattr(getattr(self.config, "trainer", None), "num_nodes", 1)
            if (self.num_device > 1 or num_nodes > 1) and not (
                torch.distributed.is_initialized()
            ):
                raise RuntimeError(
                    "batch_distribution='global' requires an initialized "
                    "torch.distributed process group for multi-device training."
                )
        dataset = self._maybe_shard_dataset(self.dataset)
        if config.iter_factory is not None:
            if config.get("batch_sampler") is not None:
                raise ValueError(
                    f"dataloader.{mode}.batch_sampler applies to the standard "
                    f"DataLoader only; set dataloader.{mode}.iter_factory to null "
                    "to use it."
                )
            factory_config = OmegaConf.to_container(config.iter_factory, resolve=True)
            return self._build_iter_factory(
                factory_config, dataset, mode, batch_distribution
            )
        return self._build_standard_dataloader(config, dataset, mode)

    def _build_standard_dataloader(self, dataloader_config, dataset=None, mode="train"):
        if dataset is None:
            dataset = self.dataset

        config = OmegaConf.to_container(dataloader_config, resolve=True)
        sampler = batch_sampler = None

        if hasattr(self.config, "sampler"):
            sampler = instantiate(self.config.sampler, dataset)
        if hasattr(self.config, "batch_sampler"):
            batch_sampler = instantiate(self.config.batch_sampler, dataset)

        # A per-mode batch sampler, e.g. speaker-balanced batches for training
        # only: a torch `BatchSampler` subclass taking
        # `(sampler, batch_size, drop_last, dataset)`. It wraps the index
        # sampler the mode's `shuffle` selects, so under DDP Lightning can
        # swap that for a `DistributedSampler` as it does for any BatchSampler.
        mode_batch_sampler = config.pop("batch_sampler", None)
        if mode_batch_sampler is not None:
            if sampler is not None or batch_sampler is not None:
                raise ValueError(
                    f"dataloader.{mode}.batch_sampler cannot be combined with a "
                    "top-level sampler or batch_sampler."
                )
            index_sampler = (
                torch.utils.data.RandomSampler(dataset)
                if config.pop("shuffle", False)
                else torch.utils.data.SequentialSampler(dataset)
            )
            batch_sampler = instantiate(
                mode_batch_sampler,
                index_sampler,
                batch_size=config.pop("batch_size", 1),
                drop_last=config.pop("drop_last", False),
                dataset=dataset,
            )

        assert not (
            sampler and batch_sampler
        ), "Cannot specify both sampler and batch_sampler"
        config.pop("dataset", None)

        # Remove default config for espnet's data loader
        config.pop("iter_factory")
        config.pop("batch_distribution", None)
        loader = torch.utils.data.DataLoader(
            dataset,
            sampler=sampler,
            batch_sampler=batch_sampler,
            collate_fn=self.collate_fn,
            **config,
        )
        log_dataloader(
            logger,
            loader,
            label=mode,
        )
        return loader

    def _build_iter_factory(
        self, factory_config, dataset=None, mode="train", batch_distribution="per_gpu"
    ):
        if dataset is None:
            dataset = self.dataset

        # espnet2 iter factories count epochs from 1 (their RNGs seed with
        # epoch - 1), while self.epoch is Lightning's 0-based current_epoch;
        # _maybe_shard_dataset keeps the 0-based convention.
        espnet2_epoch = self.epoch + 1
        sampler_config = factory_config.pop("batches")
        # Batch by the dataset's own item lengths (e.g. omniio metadata)
        # instead of collect_stats shape files: no statistics pass is needed,
        # and a rank-sharded dataset plans batches over its own shard only.
        lengths_from_dataset = sampler_config.pop("lengths_from_dataset", False)
        if lengths_from_dataset and sampler_config.get("shape_files"):
            raise ValueError(
                "batches.lengths_from_dataset takes the lengths from the "
                "dataset, so batches.shape_files must be empty; set "
                "`shape_files: []` to override the TEMPLATE default."
            )
        if batch_distribution == "global" and torch.distributed.is_initialized():
            # Match ESPnet2: every shared batch must be splittable across ranks.
            sampler_config["min_batch_size"] = torch.distributed.get_world_size()
        num_batches = None
        if lengths_from_dataset:
            if sampler_config.get("type") in CATEGORY_BATCH_TYPES:
                raise ValueError(
                    "batches.lengths_from_dataset cannot be used with the "
                    f"category batch type '{sampler_config['type']}'."
                )
            with _write_lengths_as_shape_file(dataset) as shape_file:
                if shape_file is None:
                    batches = []
                else:
                    sampler_config["shape_files"] = [shape_file]
                    batches = list(build_batch_sampler(**sampler_config))
        elif sampler_config.get("type") in CATEGORY_BATCH_TYPES:
            sampler_config.setdefault("epoch", espnet2_epoch)
            batches, _ = build_category_batch_sampler(**sampler_config)
            # The category samplers ignore num_batches. It is applied after
            # rank sharding below, so every rank keeps num_batches batches.
            num_batches = sampler_config.get("num_batches")
        else:
            batches = build_batch_sampler(**sampler_config)

        if lengths_from_dataset and self._rank_sharded:
            # Each rank already holds a disjoint shard, so its batches are its
            # own: do not stride them across ranks. Shards give different
            # batch counts, so agree on one here. EpochSyncIterator cannot do
            # it: it reports this rank's own count as its length, and
            # Lightning stops fetching at that length on the shortest rank
            # while the others wait in the has-next all_reduce.
            batches = self._equalize_rank_batches(list(batches), mode)
        elif batch_distribution == "global":
            rank, world_size = (
                (torch.distributed.get_rank(), torch.distributed.get_world_size())
                if torch.distributed.is_initialized()
                else (0, 1)
            )
            batches = list(batches)
            if world_size > 1:
                # All ranks must split the same batches in the same iteration order.
                fingerprint = hashlib.sha256(
                    repr((batches, factory_config)).encode("utf-8")
                ).hexdigest()
                fingerprints = [None] * world_size
                torch.distributed.all_gather_object(fingerprints, fingerprint)
                if len(set(fingerprints)) != 1:
                    raise RuntimeError(
                        "batch_distribution='global' requires identical batch plans "
                        "and iterator settings on every rank."
                    )
                if factory_config.get("_target_") == (
                    "espnet2.iterators.category_iter_factory.CategoryIterFactory"
                ) and not (factory_config.get("sampler_args") or {}).get("distributed"):
                    raise RuntimeError(
                        "batch_distribution='global' requires "
                        "sampler_args.distributed=True for CategoryIterFactory; "
                        "otherwise regenerated batches are duplicated across ranks."
                    )
            if not batches:
                raise RuntimeError("batch_distribution='global' received no batches.")
            for index, batch in enumerate(batches):
                if len(batch) < world_size:
                    raise RuntimeError(
                        "batch_distribution='global' cannot split "
                        f"batch {index} of size {len(batch)} "
                        f"over world_size={world_size}. "
                        "Every batch must contain at least world_size samples; "
                        "adjust the sampler's minimum batch size or use per_gpu."
                    )
            batches = [batch[rank::world_size] for batch in batches]
        elif self._get_world_info()[1] > 1:
            batches = list(batches)
            rank, world_size = self._get_world_info()
            total_batches = len(batches)
            remainder = total_batches % world_size
            if remainder != 0:
                # Drop tail batches so each rank sees the same number of batches.
                # This avoids DDP barrier deadlocks when per-rank batch counts differ.
                keep = total_batches - remainder
                logger.warning(
                    "[%s] Dropping %s tail batches to align with world_size=%s "
                    "(total=%s -> keep=%s)",
                    mode,
                    remainder,
                    world_size,
                    total_batches,
                    keep,
                )
                batches = batches[:keep]
                total_batches = len(batches)
            # Each rank takes every world_size-th whole batch, so per-rank
            # batch size equals the configured batch size and batches of any
            # size shard correctly - including the mandatory single-utterance
            # batches of espnet2's ChunkIterFactory. A `len(batch) >=
            # world_size` check would only apply to espnet2's element-wise
            # split (`[batch[rank::world_size] for batch in batches]`,
            # espnet2/tasks/abs_task.py build_sequence_iter_factory); its own
            # chunk path (build_chunk_iter_factory) strides whole batches
            # like this without any such check.
            batches = batches[rank::world_size]
            if mode not in _LOGGED_DISTRIBUTED_BATCHES:
                logger.info(
                    "[%s] distributed batches: "
                    + "world_size=%s, rank=%s, total=%s, per_rank=%s",
                    mode,
                    world_size,
                    rank,
                    total_batches,
                    len(batches),
                )
                _LOGGED_DISTRIBUTED_BATCHES.add(mode)

        if num_batches is not None:
            batches = list(batches)[:num_batches]

        log_key = f"{mode}/{batch_distribution}"
        if log_key not in _LOGGED_DISTRIBUTED_BATCHES:
            if batch_distribution != "global":
                rank, world_size = self._get_world_info()
            logger.info(
                "[%s] batch_distribution=%s, world_size=%s, rank=%s, "
                "batch_bins=%s (%s budget)",
                mode,
                batch_distribution,
                world_size,
                rank,
                sampler_config.get("batch_bins"),
                batch_distribution,
            )
            _LOGGED_DISTRIBUTED_BATCHES.add(log_key)

        # Pass dataset and batches at call time: given to `instantiate`, the
        # batch list (millions of keys) is first converted to OmegaConf nodes,
        # which are then discarded as cyclic garbage every epoch. `_args_=[]`
        # drops configured positional arguments, which the runtime dataset
        # replaces (as `instantiate(factory_config, dataset, ...)` did).
        # `_convert_="all"` gives the factory built-in lists and dicts.
        iter_factory = instantiate(
            factory_config, _args_=[], _partial_=True, _convert_="all"
        )(dataset, batches=batches)
        # espnet2 iter factories count epochs from 1 (their RNGs seed with
        # epoch - 1), while self.epoch is Lightning's 0-based current_epoch;
        # _maybe_shard_dataset keeps the 0-based convention.
        espnet2_epoch = self.epoch + 1
        loader = EpochSyncIterator(partial(iter_factory.build_iter, espnet2_epoch))
        log_dataloader(
            logger,
            loader,
            label=mode,
        )
        return loader
