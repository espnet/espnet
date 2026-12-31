# The helpers in this file are adapted from microsoft/LoRA
# (https://github.com/microsoft/LoRA):
#   Copyright (c) Microsoft Corporation. All rights reserved.
#   Licensed under the MIT License (MIT).
"""Helpers for LoRA-style PEFT layers in ESPnet."""

from typing import Dict, Set

import torch
import torch.nn as nn

from espnet2.layers.lora.layers import LoRALayer


def adapter_param_names(model: nn.Module) -> Set[str]:
    """Return the names of every trainable adapter parameter in ``model``.

    Vanilla LoRA names its parameters ``lora_A`` / ``lora_B``, but the other
    backends do not: SVFT trains ``m_entries``/``gate``, SSVD trains
    ``s``/``gate``/``K_vec``. Matching on the ``"lora_"`` substring alone would
    therefore miss them entirely. Anything that lives inside a
    :class:`LoRALayer` and is not the frozen ``weight``/``bias`` counts.
    """
    names = set()
    for module_name, module in model.named_modules():
        if not isinstance(module, LoRALayer):
            continue
        prefix = f"{module_name}." if module_name else ""
        for param_name, _ in module.named_parameters(recurse=False):
            if param_name in ("weight", "bias"):
                continue
            names.add(prefix + param_name)
    # Keep the historical substring rule as a fallback so adapters that are not
    # LoRALayer subclasses still behave as before.
    names.update(n for n, _ in model.named_parameters() if "lora_" in n)
    return names


def mark_only_lora_as_trainable(model: nn.Module, bias: str = "none") -> None:
    """Freeze every parameter that is not an adapter parameter.

    Args:
        model: The model to mutate in place.
        bias: Which bias parameters to keep trainable. One of:
            ``"none"`` (default) keeps no bias trainable;
            ``"all"`` keeps every bias in the model trainable;
            ``"lora_only"`` keeps only the biases of LoRA-adapted modules.
    """
    adapter_names = adapter_param_names(model)
    for n, p in model.named_parameters():
        if n not in adapter_names:
            p.requires_grad = False
    if bias == "none":
        return
    if bias == "all":
        for n, p in model.named_parameters():
            if "bias" in n:
                p.requires_grad = True
        return
    if bias == "lora_only":
        for m in model.modules():
            if isinstance(m, LoRALayer) and hasattr(m, "bias") and m.bias is not None:
                m.bias.requires_grad = True
        return
    raise NotImplementedError(f"Unknown bias mode: {bias}")


def adapter_buffer_names(model: nn.Module) -> Set[str]:
    """Return the names of the saved buffers of every :class:`LoRALayer`.

    DoRA keeps ``m_initialized`` in a buffer, PiSSA ``A0``/``B0``, and SVFT and
    SSVD the factors ``u``/``s_pre``/``v``. The adapter parameters are defined
    relative to these factors, and an SVD computed again may flip signs, so a
    checkpoint needs both.
    """
    names = set()
    for module_name, module in model.named_modules():
        if not isinstance(module, LoRALayer):
            continue
        prefix = f"{module_name}." if module_name else ""
        buffers = {name for name, _ in module.named_buffers(recurse=False)}
        names.update(prefix + n for n in buffers & set(module.state_dict()))
    return names


def lora_state_dict(model: nn.Module, bias: str = "none") -> Dict[str, torch.Tensor]:
    """Return a state dict containing only the adapter (and optionally bias) keys.

    Covers every backend in :mod:`espnet2.layers.lora`, not just the ones whose
    parameters happen to be named ``lora_*`` -- see :func:`adapter_param_names`.
    The buffers of the adapters are included -- see :func:`adapter_buffer_names`.
    Load the result with :func:`load_adapted_state_dict`.
    """
    my_state_dict = model.state_dict()
    adapter_keys = adapter_param_names(model) | adapter_buffer_names(model)
    if bias not in ("none", "all", "lora_only"):
        raise NotImplementedError(f"Unknown bias mode: {bias}")
    to_return = {k: my_state_dict[k] for k in my_state_dict if k in adapter_keys}
    if bias == "all":
        to_return.update(
            {k: my_state_dict[k] for k in my_state_dict if k.endswith("bias")}
        )
    elif bias == "lora_only":
        for k in adapter_keys:
            bias_name = k.rsplit(".", 1)[0] + ".bias" if "." in k else "bias"
            if bias_name in my_state_dict:
                to_return[bias_name] = my_state_dict[bias_name]
    return to_return


def load_adapted_state_dict(
    model: nn.Module, state_dict: Dict[str, torch.Tensor], strict: bool = False
) -> None:
    """Load a checkpoint into a model whose adapters are already created.

    A checkpoint saved with ``save_strategy: all`` holds the merged weights,
    which match the merged state that ``create_lora_adapter`` leaves the model
    in. ``adapter_only`` and ``required_grad_only`` leave the frozen weights
    out. The model then keeps its own pretrained weights, and the adapters must
    be merged into them after loading.

    Args:
        model: The model, with the pretrained weights already loaded if
            ``state_dict`` does not hold them.
        state_dict: The checkpoint.
        strict: Passed to ``load_state_dict``.
    """
    partial = [
        module
        for name, module in model.named_modules()
        if isinstance(module, LoRALayer)
        and (f"{name}.weight" if name else "weight") not in state_dict
    ]
    modes = [module.training for module in partial]
    # Take the current adapter out of the weight, load, and merge the new one.
    for module in partial:
        module.train()
    try:
        model.load_state_dict(state_dict, strict=strict)
    finally:
        for module, mode in zip(partial, modes):
            module.train(mode)
