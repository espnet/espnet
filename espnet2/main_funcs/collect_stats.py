import logging
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader
from typeguard import typechecked

from espnet2.fileio.datadir_writer import DatadirWriter
from espnet2.fileio.npy_scp import NpyScpWriter
from espnet2.torch_utils.device_funcs import to_device
from espnet2.train.abs_espnet_model import AbsESPnetModel


def _utterance(
    batch: Dict[str, torch.Tensor], i: int, batch_size: int
) -> Dict[str, torch.Tensor]:
    """Utterance i of a padded batch as a batch of one, without the padding.

    A tensor `x` with `x_lengths` in the batch is cut to its length. Other values
    with the batch size as their first dimension are sliced; the rest (e.g.
    Mappings) are passed as they are.
    """
    out = {}
    for name, value in batch.items():
        if isinstance(value, torch.Tensor) and value.dim() > 0:
            if value.size(0) == batch_size:
                value = value[i : i + 1]
                if f"{name}_lengths" in batch:
                    value = value[:, : int(batch[f"{name}_lengths"][i])]
        out[name] = value
    return out


@torch.no_grad()
@typechecked
def collect_stats(
    model: Union[AbsESPnetModel, None],
    train_iter: DataLoader and Iterable[Tuple[List[str], Dict[str, torch.Tensor]]],
    valid_iter: DataLoader and Iterable[Tuple[List[str], Dict[str, torch.Tensor]]],
    output_dir: Path,
    ngpu: Optional[int],
    log_interval: Optional[int],
    write_collected_feats: bool,
) -> None:
    """Perform on collect_stats mode.

    Running for deriving the shape information from data
    and gathering statistics.
    This method is used before executing train().

    Features are extracted for each utterance on its own (without the padding of
    its batch) and summed in float64, so the stats do not depend on how the keys
    are grouped into batches or jobs. With ngpu >= 1, one GPU is used.

    """

    # Collect in eval mode: in training mode a frontend picks a random channel
    # of multichannel input and specaug may run, so an utterance's features
    # would depend on the random state, and with it on how keys are split into
    # jobs. The model's mode is restored afterwards.
    was_training = model.training if model is not None else False
    if model is not None:
        model.eval()
    try:
        _collect(
            model,
            train_iter,
            valid_iter,
            output_dir,
            ngpu,
            log_interval,
            write_collected_feats,
        )
    finally:
        if model is not None:
            model.train(was_training)


def _collect(
    model,
    train_iter,
    valid_iter,
    output_dir,
    ngpu,
    log_interval,
    write_collected_feats,
):
    """Write the shapes and the feature stats of train_iter and valid_iter."""
    npy_scp_writers = {}
    for itr, mode in zip([train_iter, valid_iter], ["train", "valid"]):
        if log_interval is None:
            try:
                log_interval = max(len(itr) // 20, 10)
            except TypeError:
                log_interval = 100

        sum_dict = defaultdict(lambda: 0)
        sq_dict = defaultdict(lambda: 0)
        count_dict = defaultdict(lambda: 0)

        with DatadirWriter(output_dir / mode) as datadir_writer:
            for iiter, (keys, batch) in enumerate(itr, 1):
                batch = to_device(batch, "cuda" if ngpu > 0 else "cpu")

                # 1. Write shape file
                shape_names = [
                    name
                    for name, value in batch.items()
                    if not name.endswith("_lengths") and not isinstance(value, Mapping)
                ]
                for name in shape_names:
                    for i, (key, data) in enumerate(zip(keys, batch[name])):
                        if f"{name}_lengths" in batch:
                            lg = int(batch[f"{name}_lengths"][i])
                            data = data[:lg]
                        datadir_writer[f"{name}_shape"][key] = ",".join(
                            map(str, data.shape)
                        )

                if model is not None:
                    # 2. Extract feats of each utterance on its own, so that the
                    # features (e.g. STFT frames next to the padding) and the
                    # stats do not depend on which keys share a batch
                    for i, uttid in enumerate(keys):
                        data = model.collect_feats(**_utterance(batch, i, len(keys)))

                        # 3. Accumulate sum and square sum in float64
                        for key, v in data.items():
                            seq = v[0].cpu().numpy()
                            if f"{key}_lengths" in data:
                                # seq: (Length, Dim, ...)
                                seq = seq[: int(data[f"{key}_lengths"][0])]
                            else:
                                # seq: (Dim, ...) -> (1, Dim, ...)
                                seq = seq[None]
                            seq64 = seq.astype(np.float64)
                            sum_dict[key] += seq64.sum(0)
                            sq_dict[key] += (seq64**2).sum(0)
                            count_dict[key] += len(seq)

                            # 4. [Option] Write derived features as npy format file.
                            if write_collected_feats:
                                # Instantiate NpyScpWriter for the first iteration
                                if (key, mode) not in npy_scp_writers:
                                    p = output_dir / mode / "collect_feats"
                                    npy_scp_writers[(key, mode)] = NpyScpWriter(
                                        p / f"data_{key}", p / f"{key}.scp"
                                    )
                                # Save array as npy file
                                npy_scp_writers[(key, mode)][uttid] = seq

                if iiter % log_interval == 0:
                    logging.info(f"Niter: {iiter}")

        for key in sum_dict:
            np.savez(
                output_dir / mode / f"{key}_stats.npz",
                count=count_dict[key],
                sum=sum_dict[key],
                sum_square=sq_dict[key],
            )

        # batch_keys and stats_keys are used by aggregate_stats_dirs.py
        with (output_dir / mode / "batch_keys").open("w", encoding="utf-8") as f:
            f.write("\n".join(shape_names) + "\n")
        with (output_dir / mode / "stats_keys").open("w", encoding="utf-8") as f:
            f.write("\n".join(sum_dict) + "\n")
