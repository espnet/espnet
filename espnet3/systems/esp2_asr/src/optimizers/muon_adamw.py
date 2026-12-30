"""MuonAdamW: Muon for hidden weight matrices, AdamW for everything else.

``torch.optim.Muon`` only accepts 2D parameters, so it cannot optimize a whole
ASR model alone. :class:`MuonAdamW` splits the parameters by name and shape
between the two and behaves as one ``torch.optim.Optimizer``, so it works with
a single ``optimizer`` and ``scheduler`` in a recipe config.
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
    """Split the trainable parameters between Muon and AdamW.

    A parameter goes to Muon if it is 2D, its name matches one of
    ``muon_include`` and none of ``muon_exclude`` (both with ``re.search``).
    Every other trainable parameter goes to AdamW. Frozen parameters are
    left out of both.

    Args:
        named_params: ``(name, parameter)`` pairs, such as
            ``model.named_parameters()``.
        muon_include: Regular expressions; a name must match one of them.
        muon_exclude: Regular expressions; a matching name goes to AdamW.

    Returns:
        Two lists of ``(name, parameter)`` pairs: Muon's and AdamW's.

    Raises:
        ValueError: If the same parameter is given twice.

    Examples:
        >>> import torch
        >>> model = torch.nn.ModuleDict(
        ...     {"hidden": torch.nn.Linear(4, 4), "output": torch.nn.Linear(4, 2)}
        ... )
        >>> muon, adamw = partition_parameters(model.named_parameters(), ["hidden"])
        >>> [name for name, _ in muon]
        ['hidden.weight']
        >>> [name for name, _ in adamw]
        ['hidden.bias', 'output.weight', 'output.bias']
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
    """Raise ``ValueError`` unless each parameter is in exactly one list."""
    all_ids = [id(p) for _, p in named]
    muon_ids = {id(p) for _, p in muon}
    adamw_ids = {id(p) for _, p in adamw}
    if muon_ids & adamw_ids:
        raise ValueError("Parameters assigned to both Muon and AdamW.")
    if muon_ids | adamw_ids != set(all_ids) or len(muon) + len(adamw) != len(all_ids):
        raise ValueError("Parameter assignment is not exhaustive.")


class MuonAdamW(Optimizer):
    """One optimizer that runs Muon and AdamW on disjoint sets of parameters.

    :func:`partition_parameters` decides which parameter goes where. By default
    Muon updates the matrices inside the encoder and decoder layers, and AdamW
    updates the rest, such as embeddings, output layers, norms, biases and
    convolutions. A learning-rate scheduler sees the parameter groups of both.

    In a recipe config, set ``optimizer.named_parameters: true`` so that the
    optimizer receives the parameter names:

    .. code-block:: yaml

        optimizer:
            _target_: espnet3.systems.esp2_asr.src.optimizers.muon_adamw.MuonAdamW
            named_parameters: true
            lr: 0.002

    Args:
        params: ``(name, parameter)`` pairs, such as ``model.named_parameters()``.
        lr: Learning rate of AdamW.
        muon_lr_scale: Muon's learning rate is ``lr * muon_lr_scale``. With the
            default ``adjust_lr_fn``, Muon scales its updates to the size of
            AdamW's, so 1.0 gives both the same rate.
        weight_decay: Decoupled weight decay of AdamW.
        muon_weight_decay: Weight decay of Muon; ``weight_decay`` if None.
        betas: ``betas`` of AdamW.
        eps: ``eps`` of AdamW.
        momentum: ``momentum`` of Muon.
        nesterov: ``nesterov`` of Muon.
        ns_steps: ``ns_steps`` of Muon.
        adjust_lr_fn: ``adjust_lr_fn`` of Muon.
        muon_include: Regular expressions for the names that Muon may update.
        muon_exclude: Regular expressions for names that always go to AdamW.

    Raises:
        TypeError: If ``params`` holds tensors instead of ``(name, parameter)``
            pairs.
        ValueError: If the same parameter is given twice.

    Examples:
        >>> import torch
        >>> model = torch.nn.ModuleDict(
        ...     {"hidden": torch.nn.Linear(4, 4), "output": torch.nn.Linear(4, 2)}
        ... )
        >>> optimizer = MuonAdamW(model.named_parameters(), muon_include=["hidden"])
        >>> optimizer.muon_names
        ['hidden.weight']
        >>> model["output"](model["hidden"](torch.ones(1, 4))).sum().backward()
        >>> _ = optimizer.step()
        >>> optimizer.zero_grad()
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
        """Split ``params`` and build the two optimizers.

        The arguments are described in the class docstring. A warning is logged
        if no parameter is left for Muon.
        """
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
        """Update the parameters with both optimizers.

        Args:
            closure: Optional function that recomputes and returns the loss. It
                is called once, before either update.

        Returns:
            The value returned by ``closure``, or None without one.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for o in self._subs:
            o.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear the gradients held by both optimizers.

        Args:
            set_to_none: Set the gradients to None instead of zero.
        """
        for o in self._subs:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        """Return the states of both optimizers for a checkpoint.

        Returns:
            ``{"muon": state, "adamw": state}``; a value is None when that
            optimizer has no parameters.
        """
        return {
            "muon": self.muon.state_dict() if self.muon else None,
            "adamw": self.adamw.state_dict() if self.adamw else None,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore the states saved by :meth:`state_dict`.

        Args:
            state_dict: The dictionary returned by :meth:`state_dict` of an
                optimizer built from the same parameters and patterns.

        Raises:
            ValueError: If only one of the checkpoint and this optimizer has
                parameters for Muon, or for AdamW.
        """
        for tag, o in (("muon", self.muon), ("adamw", self.adamw)):
            if (o is None) != (state_dict.get(tag) is None):
                raise ValueError(f"Checkpoint/optimizer mismatch for {tag!r} set.")
            if o is not None:
                o.load_state_dict(state_dict[tag])
        self.param_groups = [g for o in self._subs for g in o.param_groups]
