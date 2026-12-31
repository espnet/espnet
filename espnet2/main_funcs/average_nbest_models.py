import logging
import warnings
from pathlib import Path
from typing import Collection, Dict, Optional, Sequence, Union

import torch
from typeguard import typechecked

from espnet2.torch_utils.safe_torch_load import safe_torch_load
from espnet2.train.reporter import Reporter


def _is_averaged(value: torch.Tensor) -> bool:
    """Return True for floating-point and complex tensors, which are averaged."""
    return value.is_floating_point() or value.is_complex()


def _is_counter(key: str) -> bool:
    """Return True for BatchNorm step counters, which are summed."""
    return key.endswith("num_batches_tracked")


def accumulate_state_dict(
    total: Dict[str, torch.Tensor], state_dict: Dict[str, torch.Tensor]
) -> None:
    """Add ``state_dict`` to ``total`` in place, before ``divide_state_dict``.

    Floating-point and complex tensors and ``num_batches_tracked`` counters are
    summed. Other integer and bool tensors, e.g. the internal kernel length
    ``L`` of S4, keep the value already in ``total``; a warning is logged when
    ``state_dict`` holds a different value.
    """
    for k in total:
        if _is_averaged(total[k]) or _is_counter(k):
            total[k] = total[k] + state_dict[k]
        elif not torch.equal(total[k], state_dict[k]):
            logging.warning(
                f"{k} differs between the averaged models; "
                "keeping the value of the first model"
            )


def divide_state_dict(total: Dict[str, torch.Tensor], n: int) -> None:
    """Divide the floating-point and complex tensors of ``total`` by ``n``."""
    for k in total:
        if _is_averaged(total[k]):
            total[k] = total[k] / n


@torch.no_grad()
@typechecked
def average_nbest_models(
    output_dir: Path,
    reporter: Reporter,
    best_model_criterion: Sequence[Sequence[str]],
    nbest: Union[Collection[int], int],
    suffix: Optional[str] = None,
    use_deepspeed: bool = False,
) -> None:
    """Generate averaged model from n-best models

    Args:
        output_dir: The directory contains the model file for each epoch
        reporter: Reporter instance
        best_model_criterion: Give criterions to decide the best model.
            e.g. [("valid", "loss", "min"), ("train", "acc", "max")]
        nbest: Number of best model files to be averaged
        suffix: A suffix added to the averaged model file name

    Floating-point and complex tensors are averaged, ``num_batches_tracked``
    counters are summed, and other integer and bool tensors keep the value of
    the best model (see ``accumulate_state_dict``).
    """
    if isinstance(nbest, int):
        nbests = [nbest]
    else:
        nbests = list(nbest)
    if len(nbests) == 0:
        warnings.warn("At least 1 nbest values are required")
        nbests = [1]
    if suffix is not None:
        suffix = suffix + "."
    else:
        suffix = ""

    # 1. Get nbests: List[Tuple[str, str, List[Tuple[epoch, value]]]]
    nbest_epochs = [
        (ph, k, reporter.sort_epochs_and_values(ph, k, m)[: max(nbests)])
        for ph, k, m in best_model_criterion
        if reporter.has(ph, k)
    ]

    _loaded = {}
    for ph, cr, epoch_and_values in nbest_epochs:
        _nbests = [i for i in nbests if i <= len(epoch_and_values)]
        if len(_nbests) == 0:
            _nbests = [1]

        for n in _nbests:
            if n == 0:
                continue
            elif n == 1:
                # The averaged model is same as the best model
                e, _ = epoch_and_values[0]
                op = output_dir / f"{e}epoch.pth"
                sym_op = output_dir / f"{ph}.{cr}.ave_1best.{suffix}pth"
                if sym_op.is_symlink() or sym_op.exists():
                    sym_op.unlink()
                sym_op.symlink_to(op.name)
            else:
                op = output_dir / f"{ph}.{cr}.ave_{n}best.{suffix}pth"
                logging.info(
                    f"Averaging {n}best models: " f'criterion="{ph}.{cr}": {op}'
                )

                avg = None
                # 2.a. Averaging model
                for e, _ in epoch_and_values[:n]:
                    if e not in _loaded:
                        if use_deepspeed:
                            _loaded[e] = safe_torch_load(
                                output_dir
                                / f"checkpoint_{e}"
                                / f"{e}"
                                / "mp_rank_00_model_states.pt",
                                map_location="cpu",
                            )["module"]
                        else:
                            _loaded[e] = safe_torch_load(
                                output_dir / f"{e}epoch.pth",
                                map_location="cpu",
                            )
                    states = _loaded[e]

                    if avg is None:
                        # A copy of the dict, not the dict: `states` stays in
                        # `_loaded` for the other criteria and nbest values,
                        # and the sums below are assigned to the keys of `avg`.
                        avg = states.copy()
                    else:
                        accumulate_state_dict(avg, states)
                divide_state_dict(avg, n)

                # 2.b. Save the ave model and create a symlink
                torch.save(avg, op)

        # 3. *.*.ave.pth is a symlink to the max ave model
        op = output_dir / f"{ph}.{cr}.ave_{max(_nbests)}best.{suffix}pth"
        sym_op = output_dir / f"{ph}.{cr}.ave.{suffix}pth"
        if sym_op.is_symlink() or sym_op.exists():
            sym_op.unlink()
        sym_op.symlink_to(op.name)
