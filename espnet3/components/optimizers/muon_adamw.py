"""Hybrid Muon + AdamW optimizer for ESPnet3.

``torch.optim.Muon`` only accepts 2D matrices, so it cannot be the sole
optimizer of a full ASR model. :class:`MuonAdamW` partitions the named
trainable parameters into

* a **Muon** set: 2D weight matrices of hidden layers, and
* an **AdamW** set: everything else (embeddings, output heads, norms, biases,
  conv kernels, relative-position biases, ...),

and steps both through one ``torch.optim.Optimizer`` object so that it plugs
into the single-optimizer path of ``ESPnetLightningModule`` and into learning
rate schedulers (they see the union of both optimizers' param groups).

The partition is validated to be exhaustive and non-overlapping over the
trainable parameters; any violation raises ``ValueError``.
"""

import logging
import re
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import torch
from torch.optim import AdamW, Muon, Optimizer

logger = logging.getLogger(__name__)
NamedParams = Iterable[Tuple[str, torch.nn.Parameter]]


def partition_parameters(
    named_params: NamedParams,
    muon_include: Sequence[str],
    muon_exclude: Sequence[str] = (r"pos_bias",),
) -> Tuple[List[Tuple[str, torch.nn.Parameter]], List[Tuple[str, torch.nn.Parameter]]]:
    """Split trainable named parameters into (muon, adamw) lists.

    A parameter goes to Muon iff it is trainable, has ``ndim == 2``, its name
    matches at least one ``muon_include`` regex (``re.search``) and none of the
    ``muon_exclude`` regexes. All other trainable parameters go to AdamW.
    Frozen parameters (``requires_grad=False``) are ignored.

    Raises:
        ValueError: if a parameter object appears twice, or the result is not
            an exhaustive, non-overlapping partition.
    """
    include = [re.compile(p) for p in muon_include]
    exclude = [re.compile(p) for p in muon_exclude]
    named = [(n, p) for n, p in named_params if p.requires_grad]

    seen: Dict[int, str] = {}
    for name, param in named:
        if id(param) in seen:
            raise ValueError(
                f"Parameter {name!r} is the same tensor as {seen[id(param)]!r}; "
                "pass each trainable parameter once (tied weights are not "
                "supported by the partition check)."
            )
        seen[id(param)] = name

    muon: List[Tuple[str, torch.nn.Parameter]] = []
    adamw: List[Tuple[str, torch.nn.Parameter]] = []
    for name, param in named:
        eligible = (
            param.ndim == 2
            and any(r.search(name) for r in include)
            and not any(r.search(name) for r in exclude)
        )
        (muon if eligible else adamw).append((name, param))

    _check_partition(named, muon, adamw)
    return muon, adamw


def _check_partition(named, muon, adamw) -> None:
    all_ids = [id(p) for _, p in named]
    muon_ids = {id(p) for _, p in muon}
    adamw_ids = {id(p) for _, p in adamw}
    if muon_ids & adamw_ids:
        raise ValueError("Parameters assigned to both Muon and AdamW.")
    if muon_ids | adamw_ids != set(all_ids) or len(muon) + len(adamw) != len(all_ids):
        raise ValueError("Parameter assignment is not exhaustive.")


class MuonAdamW(Optimizer):
    """Muon for hidden 2D matrices, AdamW for all remaining parameters.

    Args:
        params: Iterable of ``(name, parameter)`` pairs, i.e.
            ``model.named_parameters()``. Plain tensors are rejected because
            names are needed to tell hidden layers from embeddings/heads.
            (In an ESPnet3 recipe config set ``optimizer.named_parameters: true``.)
        lr: AdamW learning rate (also the base lr of Muon, see ``muon_lr_scale``).
        muon_lr_scale: Multiplier giving Muon's lr = ``lr * muon_lr_scale``.
            With the default ``adjust_lr_fn="match_rms_adamw"`` Muon updates are
            rescaled to AdamW's update RMS, so ``1.0`` reuses the AdamW lr.
        weight_decay: AdamW decoupled weight decay.
        muon_weight_decay: Muon decoupled weight decay (default: same value).
        betas, eps: AdamW settings.
        momentum, nesterov, ns_steps, adjust_lr_fn: forwarded to
            ``torch.optim.Muon``.
        muon_include / muon_exclude: regexes (``re.search`` on the parameter
            name) selecting / vetoing Muon eligibility; see
            :func:`partition_parameters`.
    """

    def __init__(
        self,
        params: NamedParams,
        lr: float = 2e-3,
        muon_lr_scale: float = 1.0,
        weight_decay: float = 1e-6,
        muon_weight_decay: Union[float, None] = None,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adjust_lr_fn: str = "match_rms_adamw",
        muon_include: Sequence[str] = (
            r"(^|\.)(encoder\.encoders|decoder\.decoders)\.",
        ),
        muon_exclude: Sequence[str] = (r"pos_bias",),
    ):
        """Build the Muon and AdamW sub-optimizers (see class docstring)."""
        params = list(params)
        if not all(
            isinstance(item, (tuple, list))
            and len(item) == 2
            and isinstance(item[0], str)
            for item in params
        ):
            raise TypeError(
                "MuonAdamW needs (name, parameter) pairs (model.named_parameters())."
            )
        muon_named, adamw_named = partition_parameters(
            params, muon_include, muon_exclude
        )
        self.muon_names = [n for n, _ in muon_named]
        self.adamw_names = [n for n, _ in adamw_named]
        for tag, named in (("Muon", muon_named), ("AdamW", adamw_named)):
            logger.info(
                "MuonAdamW: %s updates %d tensors (%d parameters)",
                tag,
                len(named),
                sum(p.numel() for _, p in named),
            )
        if not muon_named:
            logger.warning(
                "MuonAdamW: no parameter matches muon_include=%s, so every parameter "
                "is updated by AdamW. Set muon_include to the hidden layers of this "
                "model.",
                list(muon_include),
            )

        self.muon = (
            Muon(
                [p for _, p in muon_named],
                lr=lr * muon_lr_scale,
                weight_decay=(
                    weight_decay if muon_weight_decay is None else muon_weight_decay
                ),
                momentum=momentum,
                nesterov=nesterov,
                ns_steps=ns_steps,
                adjust_lr_fn=adjust_lr_fn,
            )
            if muon_named
            else None
        )
        self.adamw = (
            AdamW(
                [p for _, p in adamw_named],
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
            )
            if adamw_named
            else None
        )
        self._subs = [o for o in (self.muon, self.adamw) if o is not None]
        for o, tag in ((self.muon, "muon"), (self.adamw, "adamw")):
            if o is not None:
                for g in o.param_groups:
                    g["optimizer_name"] = tag

        # The base class keeps the group dicts it is given, so ``param_groups``
        # shares them with the sub-optimizers and LR schedulers drive both.
        self._built = False
        super().__init__(
            [g for o in self._subs for g in o.param_groups],
            dict(lr=lr, weight_decay=weight_decay),
        )
        self._built = True

    def add_param_group(self, param_group: dict) -> None:
        """Accept groups only while being built.

        A group added later would belong to neither sub-optimizer and would
        never be updated.

        Args:
            param_group: Parameter group given to ``torch.optim.Optimizer``.

        Raises:
            NotImplementedError: If called after construction.
        """
        if self._built:
            raise NotImplementedError("MuonAdamW does not support add_param_group")
        super().add_param_group(param_group)

    @torch.no_grad()
    def step(self, closure=None):
        """Step both sub-optimizers; ``closure`` is evaluated once, first."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for o in self._subs:
            o.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients of all parameters."""
        for o in self._subs:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        """Return ``{"muon": ..., "adamw": ...}`` sub-optimizer states."""
        return {
            "muon": self.muon.state_dict() if self.muon else None,
            "adamw": self.adamw.state_dict() if self.adamw else None,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore the state saved by :meth:`state_dict`."""
        for tag, o in (("muon", self.muon), ("adamw", self.adamw)):
            if (o is None) != (state_dict.get(tag) is None):
                raise ValueError(f"Checkpoint/optimizer mismatch for {tag!r} set.")
            if o is not None:
                o.load_state_dict(state_dict[tag])
        self.param_groups = [g for o in self._subs for g in o.param_groups]
