"""Helpers for the adapted layers."""

from typing import Dict

import torch
import torch.nn as nn

from espnet2.layers.lora.layers import LoRALayer


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Return the parameters and the buffers of the adapters in ``model``.

    The buffers are needed too: the parameters of PiSSA, SVFT and SSVD are
    relative to an SVD, and a new SVD may flip signs.
    """
    names = {
        f"{prefix}.{name}" if prefix else name
        for prefix, module in model.named_modules()
        if isinstance(module, LoRALayer)
        for name in module.adapter_names()
    }
    return {k: v for k, v in model.state_dict().items() if k in names}
