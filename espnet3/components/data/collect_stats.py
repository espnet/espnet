"""Collect batch-independent float64 statistics over extracted features."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from hydra.utils import get_object, instantiate
from omegaconf import DictConfig, OmegaConf

from espnet2.fileio.npy_scp import NpyScpWriter
from espnet2.train.collate_fn import CommonCollateFn
from espnet3.components.data.data_organizer import DataOrganizer
from espnet3.parallel.base_runner import BaseRunner, concatenate_shard_files
from espnet3.parallel.env_provider import EnvironmentProvider
from espnet3.parallel.parallel import set_parallel
from espnet3.utils.task_utils import get_espnet_model

__all__ = [
    "CollectStatsInferenceProvider",
    "CollectStatsRunner",
    "collect_stats",
    "collect_stats_batch",
]


def _select_utterance(
    batch: Dict[str, Any], batch_idx: int, batch_size: int
) -> Dict[str, Any]:
    """Select one utterance as a batch of one and remove its padding.

    Batched tensors are sliced on dimension zero. When a corresponding
    ``<name>_lengths`` tensor exists, a tensor with a time dimension is also
    truncated on dimension one. Non-batched values, including mappings and scalars, pass
    through unchanged.
    """
    selected = {}
    for name, value in batch.items():
        if (
            isinstance(value, torch.Tensor)
            and value.dim() > 0
            and value.size(0) == batch_size
        ):
            value = value[batch_idx : batch_idx + 1]
            lengths = batch.get(f"{name}_lengths")
            if lengths is not None and value.dim() > 1:
                value = value[:, : int(lengths[batch_idx])]
        selected[name] = value
    return selected


def _initialize_float64_stats() -> Dict[str, Any]:
    """Initialize one feature's float64 accumulators."""
    return {"sum": np.float64(0.0), "sq": np.float64(0.0), "count": 0}


def collect_stats_batch(
    idxs: List[int],
    model=None,
    dataset=None,
    collate_fn=None,
    device: Optional[torch.device] = None,
    write_collected_feats: bool = False,
    collect_stats_kwargs: Optional[Dict[str, Any]] = None,
):
    """Compute padding-independent feature statistics for one input batch.

    Features are extracted one utterance at a time without the surrounding
    batch's padding, then summed in float64, so the statistics do not depend
    on which utterances share a batch or a shard.
    """
    structured_items: List[Tuple[str, Any]] = []
    for i in idxs:
        item = dataset[i]
        # CombinedDataset returns (uid, sample) when use_espnet_collator is
        # True (set by collect_stats for CommonCollateFn). Some test doubles
        # also return (uid, sample) when use_espnet_preprocessor is True.
        # ASR recipes usually have both flags; enhancement often has only the
        # collator flag, so checking preprocessor alone double-wraps the
        # sample and CommonCollateFn then fails with
        # TypeError: unhashable type: 'dict'.
        already_paired = (
            hasattr(dataset, "use_espnet_collator") and dataset.use_espnet_collator
        ) or (
            hasattr(dataset, "use_espnet_preprocessor")
            and dataset.use_espnet_preprocessor
        )
        if already_paired:
            uid, sample = item
        else:
            uid, sample = str(i), item
        structured_items.append((uid, sample))

    batch = collate_fn(structured_items)
    if not isinstance(batch, Sequence) or len(batch) != 2:
        raise RuntimeError(
            "collect_stats expects the collate function to return (uids, batch_dict)."
        )

    uids, features = batch  # type: ignore[misc]
    if not isinstance(features, dict):
        raise RuntimeError(
            "collect_stats expects collate_fn to return a mapping for batch tensors."
        )

    tensors = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in features.items()
    }

    extra_kwargs = dict(collect_stats_kwargs or {})
    conflict = set(extra_kwargs).intersection(tensors)
    if conflict:
        raise ValueError(
            "collect_stats kwargs conflict with batch tensors: " + ", ".join(conflict)
        )

    # "<name>_lengths" is a naming contract shared with espnet2's collate
    # functions: it carries the unpadded lengths of "<name>", not a stream of
    # its own, so it is skipped here and used to trim the padding instead.
    shape_info = defaultdict(dict)
    for name, tensor in tensors.items():
        if name.endswith("_lengths") or isinstance(tensor, Mapping):
            continue
        lengths = tensors.get(f"{name}_lengths")
        for batch_idx, uid in enumerate(list(uids)):
            row = tensor[batch_idx]
            if lengths is not None:
                row = row[: int(lengths[batch_idx])]
            shape_info[name][uid] = ",".join(map(str, row.shape))

    stats = defaultdict(_initialize_float64_stats)
    feats = defaultdict(dict)
    for batch_idx, uid in enumerate(list(uids)):
        with torch.no_grad():
            utterance_feats = model.collect_feats(
                **{
                    **_select_utterance(tensors, batch_idx, len(uids)),
                    **extra_kwargs,
                }
            )
        utterance_feats = {
            k: (v.detach().cpu().numpy() if hasattr(v, "detach") else v)
            for k, v in utterance_feats.items()
        }

        for feat_key, value in utterance_feats.items():
            seq = value[0]
            if f"{feat_key}_lengths" in utterance_feats:
                length = int(utterance_feats[f"{feat_key}_lengths"][0])
                seq = seq[:length]
            else:
                seq = seq[None]

            seq = np.asarray(seq)
            seq64 = seq.astype(np.float64)
            stats[feat_key]["sum"] += seq64.sum(0)
            stats[feat_key]["sq"] += (seq64**2).sum(0)
            stats[feat_key]["count"] += len(seq)
            shape_info[feat_key][uid] = ",".join(map(str, seq.shape))
            if write_collected_feats:
                feats[feat_key][uid] = seq

    if write_collected_feats:
        return stats, shape_info, dict(feats)
    else:
        return stats, shape_info


def _build_collate_fn(dataloader_config):
    if not isinstance(dataloader_config, DictConfig):
        dataloader_config = (
            OmegaConf.create(dataloader_config)
            if dataloader_config is not None
            else OmegaConf.create({})
        )

    if (
        hasattr(dataloader_config, "collate_fn")
        and dataloader_config.collate_fn is not None
    ):
        return instantiate(dataloader_config.collate_fn)
    else:
        return CommonCollateFn(int_pad_value=-1)


def _build_dataset(config: DictConfig):
    dataset = _instantiate_dataset(
        config.dataset_config, config.mode, config.get("train_mode", False)
    )
    shard_idx = config.get("shard_idx")
    if shard_idx is not None:
        if not hasattr(dataset, "shard"):
            raise RuntimeError("Dataset does not support sharding")
        dataset = dataset.shard(shard_idx)

    if hasattr(dataset, "use_espnet_collator"):
        dataset.use_espnet_collator = True
    return dataset


def _build_model(config: DictConfig):
    model_config = config.model_config
    if not isinstance(model_config, DictConfig):
        model_config = OmegaConf.create(model_config)
    task = config.get("task")
    if task:
        model = get_espnet_model(task, model_config)
    else:
        model = instantiate(model_config)

    collect_fn = getattr(model, "collect_feats", None)
    if collect_fn is None or not callable(collect_fn):
        raise AttributeError(
            "Model is missing required callable 'collect_feats' method."
        )
    return model


def _chunk_indices(num_items: int, batch_size: int) -> List[List[int]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    batches = [
        list(range(i, min(i + batch_size, num_items)))
        for i in range(0, num_items, batch_size)
    ]
    return [b for b in batches if b]


def _instantiate_dataset(dataset_config, mode: str, train_mode: bool = False):
    """Return one split of the configured organizer, built for statistics.

    A ``DataOrganizer`` is built with ``train_mode`` (``False`` unless asked
    otherwise), so by default the train split's ESPnet preprocessor applies
    no random augmentation, as ESPnet2 collects statistics
    (``build_preprocess_fn(args, train=False)``): the feature statistics and
    the shape files the sampler batches by then do not change from one run
    to the next. Another organizer is built as configured.
    """
    if not isinstance(dataset_config, DictConfig):
        dataset_config = OmegaConf.create(dataset_config)

    # a target may be a factory function, which hydra also instantiates
    target = dataset_config.get("_target_", None)
    built = get_object(target) if target is not None else None
    is_organizer = isinstance(built, type) and issubclass(built, DataOrganizer)
    organizer = instantiate(
        dataset_config, **({"train_mode": train_mode} if is_organizer else {})
    )
    dataset = getattr(organizer, mode, None)
    if dataset is None:
        raise ValueError(f"Dataset organizer does not provide split '{mode}'")
    return dataset


def _get_dataset_length(
    dataset_config,
    mode: str,
    shard_idx: Optional[int] = None,
    train_mode: bool = False,
) -> int:
    dataset = _instantiate_dataset(dataset_config, mode, train_mode)
    if shard_idx is not None:
        if not hasattr(dataset, "shard"):
            raise RuntimeError("Dataset does not support sharding")
        dataset = dataset.shard(shard_idx)
    return len(dataset)


def _persist_feats_for_key(
    writer: NpyScpWriter,
    feats: Dict[str, Dict[str, np.ndarray]],
    feat_key: str,
    uids_in_order: List[str],
) -> None:
    """Write one collected feature key to its SCP-backed numpy store."""
    for uid in uids_in_order:
        seq = feats[feat_key][uid]
        if not isinstance(seq, np.ndarray):
            seq = np.asarray(seq)
        writer[uid] = seq


def _read_lines_if_exists(path: Path) -> List[str]:
    """Return text lines from path when the file exists."""
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def _concatenate_and_sort_by_key(
    shard_dirs: Sequence[Path], relative_name: str, out_path: Path
) -> bool:
    """Concatenate shard text files and stably sort their lines by key."""
    if not concatenate_shard_files(shard_dirs, relative_name, out_path):
        return False
    lines = out_path.read_text(encoding="utf-8").splitlines()
    lines.sort(key=lambda line: (line.split(maxsplit=1) or [""])[0])
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return True


class CollectStatsInferenceProvider(EnvironmentProvider):
    """EnvironmentProvider tailored for collect-stats jobs."""

    def __init__(
        self,
        model_config,
        dataset_config,
        dataloader_config,
        mode: str,
        task: Optional[str] = None,
        shard_idx: Optional[int] = None,
        params: Optional[Dict[str, Any]] = None,
    ):
        """Initialize CollectStatsInferenceProvider object."""
        config = OmegaConf.create(
            {
                "model_config": model_config,
                "dataset_config": dataset_config,
                "dataloader_config": dataloader_config,
                "mode": mode,
                "task": task,
                "shard_idx": shard_idx,
                **(params or {}),
            }
        )
        super().__init__(config)

    def build_env_local(self) -> Dict[str, Any]:
        """Build the environment once on the driver for local inference."""
        env = dict()
        collate_fn = _build_collate_fn(self.config.dataloader_config)
        env["collate_fn"] = collate_fn

        dataset = _build_dataset(self.config)
        if hasattr(dataset, "use_espnet_collator"):
            dataset.use_espnet_collator = isinstance(collate_fn, CommonCollateFn)

        env["dataset"] = dataset

        device = env.get("device")
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        env["device"] = device

        env["model"] = _build_model(self.config).to(device).eval()
        env["write_collected_feats"] = self.config.write_collected_feats
        return env

    def build_worker_setup_fn(self):
        """Return a Dask worker setup function that builds dataset/model."""
        dataloader_config = self.config.dataloader_config
        config = self.config

        def setup():
            env = dict()
            collate_fn = _build_collate_fn(dataloader_config)
            env["collate_fn"] = collate_fn

            dataset = _build_dataset(config)
            if hasattr(dataset, "use_espnet_collator"):
                dataset.use_espnet_collator = isinstance(collate_fn, CommonCollateFn)
            env["dataset"] = dataset

            device = env.get("device")
            if device is None:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            env["device"] = device

            env["model"] = _build_model(config).to(device).eval()
            env["write_collected_feats"] = self.config.write_collected_feats
            return env

        return setup


class CollectStatsRunner(BaseRunner):
    """Runner that executes collect-stats over batches of indices."""

    # Minimum seconds between shape-file flushes; non-positive values disable them.
    shape_flush_interval: float = 60.0

    def __init__(
        self,
        provider: EnvironmentProvider,
        output_dir: str | Path,
        mode: str,
        write_collected_feats: bool = False,
        **kwargs,
    ):
        """Initialize CollectStatsRunner object."""
        super().__init__(
            provider,
            output_dir=output_dir,
            shard_subdir=mode,
            **kwargs,
        )
        self.mode = mode
        self.write_collected_feats = write_collected_feats

    @staticmethod
    def forward(
        batch_indices: Iterable[int] | int,
        dataset,
        model,
        collate_fn,
        device,
        write_collected_feats: bool = False,
        collect_stats_kwargs: Optional[Dict[str, Any]] = None,
        **env,
    ):
        """Process a batch of dataset indices and compute feature statistics."""
        if isinstance(batch_indices, Iterable) and not isinstance(
            batch_indices, (str, bytes)
        ):
            indices = [int(i) for i in batch_indices]
        else:
            indices = [int(batch_indices)]

        return collect_stats_batch(
            indices,
            model=model,
            dataset=dataset,
            collate_fn=collate_fn,
            device=device,
            write_collected_feats=write_collected_feats,
            collect_stats_kwargs=collect_stats_kwargs,
        )

    @staticmethod
    def open_writers(
        shard_dir: Optional[Path],
        write_collected_feats: bool = False,
        **env,
    ) -> Dict[str, Any]:
        """Create per-shard writer state."""
        return {
            "_shard_dir": shard_dir,
            "_write_feats": write_collected_feats,
            "_last_flushed_at": time.monotonic(),
            "shape_handles": {},
            "feat_writers": {},
        }

    @classmethod
    def write_record(
        cls,
        writers: Dict[str, Any],
        result,
        state: Dict[str, Any],
        **env,
    ) -> None:
        """Merge per-batch stats and persist shapes/features."""
        write_feats = writers["_write_feats"]
        shard_dir: Path = writers["_shard_dir"]

        if write_feats:
            stats, shape_info, feats = result
        else:
            stats, shape_info = result
            feats = None

        sum_acc = state.setdefault("sum", defaultdict(np.float64))
        sq_acc = state.setdefault("sq", defaultdict(np.float64))
        count_acc = state.setdefault("count", defaultdict(int))
        for feat_key, agg in stats.items():
            sum_acc[feat_key] += np.asarray(agg["sum"], dtype=np.float64)
            sq_acc[feat_key] += np.asarray(agg["sq"], dtype=np.float64)
            count_acc[feat_key] += agg["count"]

        for feat_key, uid2shape in shape_info.items():
            handle = writers["shape_handles"].get(feat_key)
            if handle is None:
                handle = (shard_dir / f"{feat_key}_shape").open("w", encoding="utf-8")
                writers["shape_handles"][feat_key] = handle
            for uid, shape_str in uid2shape.items():
                handle.write(f"{uid} {shape_str}\n")

            if write_feats and feats is not None and feat_key in feats:
                writer = writers["feat_writers"].get(feat_key)
                if writer is None:
                    feat_root = shard_dir / "collect_feats"
                    writer = NpyScpWriter(
                        feat_root / f"data_{feat_key}",
                        feat_root / f"{feat_key}.scp",
                    )
                    writers["feat_writers"][feat_key] = writer
                _persist_feats_for_key(writer, feats, feat_key, list(uid2shape.keys()))

        checked_at = time.monotonic()
        last_flushed_at = writers.setdefault("_last_flushed_at", checked_at)
        should_flush_shapes = (
            cls.shape_flush_interval > 0
            and checked_at - last_flushed_at >= cls.shape_flush_interval
        )
        if should_flush_shapes:
            for handle in writers["shape_handles"].values():
                handle.flush()
            writers["_last_flushed_at"] = checked_at

    @staticmethod
    def close_writers(
        writers: Dict[str, Any],
        state: Dict[str, Any],
        **env,
    ) -> Optional[Dict[str, Any]]:
        """Close shard writers and flush shard summary files."""
        shard_dir = writers["_shard_dir"]
        shape_handles = writers.get("shape_handles", {})
        feat_writers = writers.get("feat_writers", {})
        for handle in shape_handles.values():
            handle.close()
        for writer in feat_writers.values():
            writer.close()
        shape_keys = sorted(shape_handles.keys())
        feat_keys_written = sorted(feat_writers.keys())
        stats_keys = sorted(state.get("sum", {}).keys())
        (shard_dir / "shape_keys.txt").write_text(
            "\n".join(shape_keys) + ("\n" if shape_keys else ""),
            encoding="utf-8",
        )
        (shard_dir / "feat_keys_written.txt").write_text(
            "\n".join(feat_keys_written) + ("\n" if feat_keys_written else ""),
            encoding="utf-8",
        )
        (shard_dir / "stats_keys.txt").write_text(
            "\n".join(stats_keys) + ("\n" if stats_keys else ""),
            encoding="utf-8",
        )
        for key in stats_keys:
            np.savez(
                shard_dir / f"{key}_stats.npz",
                count=state["count"][key],
                sum=state["sum"][key],
                sum_square=state["sq"][key],
            )

    def merge(self, shard_dirs: List[Path]) -> Dict[str, Any]:
        """Merge shard outputs into aggregated statistics for one split."""
        shape_keys: set = set()
        feat_keys_written: set = set()
        stats_keys: set = set()
        sum_dict: Dict[str, Any] = defaultdict(np.float64)
        sq_dict: Dict[str, Any] = defaultdict(np.float64)
        count_dict: Dict[str, int] = defaultdict(int)
        for shard_dir in shard_dirs:
            shape_keys.update(_read_lines_if_exists(shard_dir / "shape_keys.txt"))
            feat_keys_written.update(
                _read_lines_if_exists(shard_dir / "feat_keys_written.txt")
            )
            for key in _read_lines_if_exists(shard_dir / "stats_keys.txt"):
                stats_keys.add(key)
                data = np.load(shard_dir / f"{key}_stats.npz")
                sum_dict[key] += np.asarray(data["sum"], dtype=np.float64)
                sq_dict[key] += np.asarray(data["sum_square"], dtype=np.float64)
                count_dict[key] += data["count"]

        mode_dir = self.output_dir / self.mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        for feat_key in shape_keys:
            _concatenate_and_sort_by_key(
                shard_dirs, f"{feat_key}_shape", mode_dir / f"{feat_key}_shape"
            )

        if self.write_collected_feats and feat_keys_written:
            feat_dir = mode_dir / "collect_feats"
            feat_dir.mkdir(parents=True, exist_ok=True)
            for feat_key in feat_keys_written:
                _concatenate_and_sort_by_key(
                    shard_dirs,
                    f"collect_feats/{feat_key}.scp",
                    feat_dir / f"{feat_key}.scp",
                )
        return {
            "sum": dict(sum_dict),
            "sq": dict(sq_dict),
            "count": dict(count_dict),
        }


def _collect_stats_common(
    model_config,
    dataset_config,
    dataloader_config,
    mode: str,
    output_dir: Path,
    task: Optional[str],
    write_collected_feats: bool,
    batch_size: int,
    shard_idx: Optional[int] = None,
    train_mode: bool = False,
):
    num_items = _get_dataset_length(dataset_config, mode, shard_idx, train_mode)
    index_batches = _chunk_indices(num_items, batch_size) if num_items else []

    provider = CollectStatsInferenceProvider(
        model_config=model_config,
        dataset_config=dataset_config,
        dataloader_config=dataloader_config,
        mode=mode,
        task=task,
        shard_idx=shard_idx,
        params={
            "write_collected_feats": write_collected_feats,
            "train_mode": train_mode,
        },
    )
    runner = CollectStatsRunner(
        provider,
        output_dir=output_dir,
        mode=mode,
        write_collected_feats=write_collected_feats,
    )

    if not index_batches:
        return {}, {}, {}

    aggregated = runner(index_batches)
    return aggregated["sum"], aggregated["sq"], aggregated["count"]


def collect_stats(
    model_config,
    dataset_config,
    dataloader_config,
    mode: str,
    output_dir: Path,
    task: Optional[str] = None,
    parallel_config: Optional[DictConfig] = None,
    write_collected_feats: bool = False,
    batch_size: int = 4,
    train_mode: bool = False,
):
    """Collect padding-independent float64 feature-normalization statistics.

    Runs the runner-based collection once, optionally configuring parallel
    execution via :func:`espnet3.parallel.set_parallel` when ``parallel_config``
    is provided. Each utterance is extracted without its batch's padding and
    accumulated in float64, so with ``train_mode=False`` the results do not
    depend on how utterances are grouped into batches or shards (up to float64
    rounding).

    Args:
        model_config: Configuration object used to instantiate the model that
            extracts features from the input examples.
        dataset_config: Configuration of the dataset organizer providing the
            split specified by ``mode``.
        dataloader_config: Dataloader configuration.
        mode: Name of the dataset split to process (``train`` or ``valid``).
        output_dir: Directory where aggregated statistics and optionally
            collected features are written.
        task: Name of the ESPnet task. If ``None``, ``model_config`` should be
            directly instantiable.
        parallel_config: Configuration for parallel execution.
        write_collected_feats: Whether to persist the raw collected features.
        batch_size: Number of dataset items processed per batch.
        train_mode: Build the train split's ESPnet preprocessor in training
            mode, so its random augmentation is applied. ``False`` by
            default, as in ESPnet2: the statistics and shape files are then
            the same on every run and match the unaugmented input the model
            sees at inference.

    Returns:
        None: Aggregated statistics are saved under ``output_dir / mode``.
    """
    mode_config = getattr(dataloader_config, mode, None)
    if mode_config is not None and hasattr(mode_config, "multiple_iterator"):
        raise RuntimeError(
            "ESPnet3 does not support multiple_iterator. "
            "If you need sharding, select a shard explicitly "
            "(e.g., point the dataset/shape files to split.*) "
            "and run collect_stats on that shard."
        )
    if parallel_config is not None:
        set_parallel(parallel_config)
    sum_dict, sq_dict, count_dict = _collect_stats_common(
        model_config=model_config,
        dataset_config=dataset_config,
        dataloader_config=dataloader_config,
        mode=mode,
        output_dir=output_dir,
        task=task,
        write_collected_feats=write_collected_feats,
        batch_size=batch_size,
        train_mode=train_mode,
    )

    mode_dir = output_dir / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    for key in sum_dict:
        np.savez(
            mode_dir / f"{key}_stats.npz",
            count=count_dict[key],
            sum=sum_dict[key],
            sum_square=sq_dict[key],
        )
    with open(mode_dir / "stats_keys", "w") as f:
        f.write("\n".join(sum_dict) + "\n")
