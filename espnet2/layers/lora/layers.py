# LoRALayer, Embedding and Linear are adapted from microsoft/LoRA
# (https://github.com/microsoft/LoRA):
#   Copyright (c) Microsoft Corporation. All rights reserved.
#   Licensed under the MIT License (MIT).
# DoRA, PiSSA, SVFT and SSVD are implemented from their papers.
"""Parameter-efficient fine-tuning (PEFT) layers.

LoRA   : https://arxiv.org/abs/2106.09685
DoRA   : https://arxiv.org/abs/2402.09353
PiSSA  : https://arxiv.org/abs/2404.02948
SVFT   : https://arxiv.org/abs/2405.19597
SSVD   : https://arxiv.org/abs/2509.02830
"""

import math
from typing import Optional, Set

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALayer:
    """Base of the adapted layers. It comes before the ``nn`` class in the bases.

    ``weight`` holds the pretrained weight in train mode. In eval mode it holds
    the merged weight, ``weight + delta()``. State dicts always hold the merged
    weight, and loading accepts

    * the weight and the adapter: the weight is merged,
    * the adapter only: it is applied to the weight that the layer has,
    * the weight only: it is a pretrained weight, and the adapter starts again.
    """

    # Name of the buffer that tells if the adapter was computed from the weight
    init_flag: Optional[str] = None
    # False if delta() cannot be undone with the adapter alone
    mergeable = True

    def _setup(self, r: int, lora_alpha: int, lora_dropout: float = 0.0):
        self.r = r
        self.scaling = lora_alpha / r if r > 0 else 0.0
        self.lora_dropout = nn.Dropout(lora_dropout)
        self.merged = False
        self._initialized = False
        self.weight.requires_grad = False
        if self.init_flag is not None:
            self.register_buffer(self.init_flag, torch.tensor(False))

    def _setup_low_rank(self, in_features: int, out_features: int):
        if self.r <= 0:
            raise ValueError(f"{type(self).__name__} requires r > 0.")
        self.lora_A = nn.Parameter(self.weight.new_zeros(self.r, in_features))
        self.lora_B = nn.Parameter(self.weight.new_zeros(out_features, self.r))

    def delta(self) -> torch.Tensor:
        """Return the change that the adapter makes to the pretrained weight."""
        return self.lora_B @ self.lora_A * self.scaling

    def _init_from_weight(self):
        """Compute the adapter from the pretrained weight."""

    def adapter_names(self) -> Set[str]:
        """Return the names of the parameters and the saved buffers of the adapter."""
        names = self._parameters.keys() | self._buffers.keys()
        return names - self._non_persistent_buffers_set - {"weight", "bias"}

    def reset_adapter(self):
        """Start again from an adapter that does not change the weight."""
        for name in self.adapter_names() & self._parameters.keys():
            nn.init.zeros_(self._parameters[name])
        if hasattr(self, "lora_A"):
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        if self.init_flag is not None:
            getattr(self, self.init_flag).fill_(False)
        self._initialized = False

    def _is_initialized(self) -> bool:
        # Reading a buffer waits for the GPU, so True is remembered.
        if not self._initialized:
            self._initialized = self.init_flag is None or bool(
                getattr(self, self.init_flag)
            )
        return self._initialized

    @torch.no_grad()
    def init_adapter(self):
        """Compute the adapter from the pretrained weight if it is not done yet.

        This cannot be done in the constructor: the pretrained weight is loaded
        later, from ``init_param``.
        """
        if not self._is_initialized():
            self._init_from_weight()
            getattr(self, self.init_flag).fill_(True)

    @torch.no_grad()
    def train(self, mode: bool = True):
        super().train(mode)
        if self.mergeable and self.merged == mode:
            if self._is_initialized():
                self.weight.add_(self.delta(), alpha=-1 if mode else 1)
            self.merged = not mode
        return self

    @torch.no_grad()
    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.mergeable and not self.merged and self._is_initialized():
            destination[prefix + "weight"] = self.weight + self.delta()

    def _load_from_state_dict(self, state_dict, prefix, *args):
        has_weight = prefix + "weight" in state_dict
        found = [prefix + n in state_dict for n in self.adapter_names()]
        mode = self.training
        if any(found) and not has_weight:
            self.train()  # take the current adapter out of the weight
        super()._load_from_state_dict(state_dict, prefix, *args)
        self._initialized = False
        if has_weight:
            self.merged = self.mergeable and all(found)
            if not all(found):
                self.reset_adapter()
        self.train(mode)


class Embedding(LoRALayer, nn.Embedding):
    """LoRA for ``nn.Embedding``."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        r: int = 0,
        lora_alpha: int = 1,
        **kwargs,
    ):
        nn.Embedding.__init__(self, num_embeddings, embedding_dim, **kwargs)
        self._setup(r, lora_alpha)
        self._setup_low_rank(num_embeddings, embedding_dim)
        self.reset_adapter()

    def reset_adapter(self):
        nn.init.zeros_(self.lora_A)
        nn.init.normal_(self.lora_B)

    def delta(self):
        return super().delta().T

    def forward(self, x: torch.Tensor):
        result = nn.Embedding.forward(self, x)
        if self.merged:
            return result
        low_rank = F.embedding(x, self.lora_A.T, self.padding_idx) @ self.lora_B.T
        return result + low_rank * self.scaling


class _AdaptedLinear(LoRALayer, nn.Linear):
    """Base of the adapted ``nn.Linear`` layers."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        self._setup(r, lora_alpha, lora_dropout)

    def forward(self, x: torch.Tensor):
        self.init_adapter()
        weight = self.weight if self.merged else self.weight + self.delta()
        return F.linear(x, weight, self.bias)


class Linear(_AdaptedLinear):
    """LoRA (Hu et al., 2021)."""

    def __init__(self, in_features: int, out_features: int, *args, **kwargs):
        super().__init__(in_features, out_features, *args, **kwargs)
        self._setup_low_rank(in_features, out_features)
        self.reset_adapter()

    def _low_rank(self, x: torch.Tensor):
        return x @ self.lora_A.T @ self.lora_B.T * self.scaling

    def forward(self, x: torch.Tensor):
        self.init_adapter()
        result = F.linear(x, self.weight, self.bias)
        if self.merged:
            return result
        return result + self._low_rank(self.lora_dropout(x))


class DoraLinear(Linear):
    """DoRA (Liu et al., 2024).

    The weight is ``m * V / ||V||`` with a trained magnitude ``m`` for each row
    and ``V = weight + BA``. The norm is detached from the gradient, as in the
    paper. ``weight`` is never merged, because ``||V||`` is lost after merging.
    Eval mode computes the adapted weight once and keeps it next to ``weight``.
    """

    init_flag = "m_initialized"
    mergeable = False

    def __init__(self, in_features: int, out_features: int, *args, **kwargs):
        super().__init__(in_features, out_features, *args, **kwargs)
        self.lora_m = nn.Parameter(self.weight.new_zeros(out_features, 1))
        self._eval_weight = None

    def _init_from_weight(self):
        self.lora_m.copy_(torch.linalg.norm(self.weight, dim=1, keepdim=True))

    def train(self, mode: bool = True):
        self._eval_weight = None
        return super().train(mode)

    @torch.no_grad()
    def _get_eval_weight(self) -> torch.Tensor:
        cached = self._eval_weight
        # ``to()`` moves or converts ``weight`` but not the kept one.
        if (
            cached is None
            or cached.device != self.weight.device
            or cached.dtype != self.weight.dtype
        ):
            v = self.weight + self.delta()
            norm = torch.linalg.norm(v, dim=1, keepdim=True)
            self._eval_weight = self.lora_m / norm * v
        return self._eval_weight

    def forward(self, x: torch.Tensor):
        self.init_adapter()
        if not self.training:
            return F.linear(x, self._get_eval_weight(), self.bias)
        norm = torch.linalg.norm(self.weight + self.delta(), dim=1).detach()
        scale = self.lora_m.view(-1) / norm
        result = F.linear(x, self.weight, self.bias)
        if self.training and self.lora_dropout.p > 0:
            x = self.lora_dropout(x)
            base = F.linear(x, self.weight)
        else:
            base = result if self.bias is None else result - self.bias
        result = result + ((scale - 1) * base).to(result.dtype)
        return result + scale * self._low_rank(x)


class PiSSALinear(Linear):
    """PiSSA (Meng et al., 2024).

    ``lora_A`` and ``lora_B`` start from the top ``r`` singular vectors of the
    weight. ``A0`` and ``B0`` keep their initial values, so ``BA - B0 A0`` is the
    change of the weight.
    """

    init_flag = "pissa_initialized"

    def __init__(self, in_features: int, out_features: int, *args, **kwargs):
        super().__init__(in_features, out_features, *args, **kwargs)
        self.register_buffer("A0", torch.zeros_like(self.lora_A))
        self.register_buffer("B0", torch.zeros_like(self.lora_B))

    def _init_from_weight(self):
        u, s, v = torch.linalg.svd(self.weight.float(), full_matrices=False)
        root = s[: self.r].sqrt()
        for a, b in ((self.lora_A, self.lora_B), (self.A0, self.B0)):
            a.copy_(root.unsqueeze(1) * v[: self.r])
            b.copy_(u[:, : self.r] * root)

    def delta(self):
        return (self.lora_B @ self.lora_A - self.B0 @ self.A0) * self.scaling

    def _low_rank(self, x: torch.Tensor):
        a = torch.cat([self.lora_A, self.A0])
        b = torch.cat([self.lora_B, -self.B0], dim=1)
        return x @ a.T @ b.T * self.scaling


class SVFTLinear(_AdaptedLinear):
    """SVFT (Lingam et al., 2024): a trained banded matrix in the SVD basis.

    ``off_diag`` is the number of diagonals on each side of the main one. It is
    ``r`` by default.
    """

    init_flag = "svd_initialized"

    def __init__(self, *args, off_diag: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.off_diag = self.r if off_diag is None else off_diag
        if self.off_diag < 0:
            raise ValueError(f"off_diag must be >= 0, got {self.off_diag}.")
        n = min(self.out_features, self.in_features)
        row, col = [], []
        for d in range(-self.off_diag, self.off_diag + 1):
            i = torch.arange(n - abs(d))
            row.append(i + max(-d, 0))
            col.append(i + max(d, 0))
        # Not saved: n-best averaging would sum these integers.
        self.register_buffer("band_row", torch.cat(row), persistent=False)
        self.register_buffer("band_col", torch.cat(col), persistent=False)

        self.m_entries = nn.Parameter(self.weight.new_zeros(len(self.band_row)))
        self.gate = nn.Parameter(self.weight.new_zeros(()))
        self.register_buffer("u", self.weight.new_zeros(self.out_features, n))
        self.register_buffer("s_pre", self.weight.new_zeros(n))
        self.register_buffer("v", self.weight.new_zeros(n, self.in_features))

    def _init_from_weight(self):
        u, s, v = torch.linalg.svd(self.weight.float(), full_matrices=False)
        self.u.copy_(u)
        self.s_pre.copy_(s)
        self.v.copy_(v)

    def delta(self):
        entries = self.m_entries * torch.sigmoid(self.gate)
        if self.off_diag == 0:
            return (self.u * entries) @ self.v
        m = entries.new_zeros(len(self.s_pre), len(self.s_pre))
        m[self.band_row, self.band_col] = entries
        return self.u @ m @ self.v


class SSVDLinear(_AdaptedLinear):
    """SSVD (Wang et al., ASRU 2025).

    With ``weight = u diag(s_pre) v``, the adapter changes the top ``k`` singular
    values and rotates the top ``k`` rows of ``v``. ``k`` is ``rotation_ratio``
    times the number of singular values, or ``r``.

    ``rotation_map`` is ``"cayley"`` for the exact rotation
    ``(I - S)^{-1} (I + S)``, or ``"linear"`` for its first-order approximation
    ``I + 2S``, which the paper uses and which is much faster.
    """

    init_flag = "svd_initialized"

    def __init__(
        self,
        *args,
        rotation_ratio: Optional[float] = None,
        rotation_map: str = "linear",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if rotation_map not in ("linear", "cayley"):
            raise ValueError(
                f"rotation_map must be 'linear' or 'cayley', got {rotation_map!r}."
            )
        self.rotation_map = rotation_map
        n = min(self.out_features, self.in_features)
        if rotation_ratio is None:
            k = self.r
        elif 0.0 < rotation_ratio <= 1.0:
            k = int(n * rotation_ratio)
        else:
            raise ValueError(f"rotation_ratio must be in (0, 1], got {rotation_ratio}.")
        if not 1 <= k <= n:
            raise ValueError(
                f"r={self.r} and rotation_ratio={rotation_ratio} give k={k}, "
                f"which must be between 1 and {n}."
            )
        self.k_trainable = k

        # If the layer has more inputs than outputs, these factorize weight.T.
        self.wide = self.out_features < self.in_features
        longer = max(self.out_features, self.in_features)
        self.register_buffer("u", self.weight.new_zeros(longer, n))
        self.register_buffer("s_pre", self.weight.new_zeros(n))
        self.register_buffer("v", self.weight.new_zeros(n, n))
        self.s = nn.Parameter(self.weight.new_zeros(k))
        self.gate = nn.Parameter(self.weight.new_zeros(1))
        self.K_vec = nn.Parameter(self.weight.new_zeros(k * (k - 1) // 2))
        # Not saved: n-best averaging would sum these integers.
        self.register_buffer(
            "K_triu_idx", torch.triu_indices(k, k, offset=1), persistent=False
        )

    def _init_from_weight(self):
        weight = self.weight.T if self.wide else self.weight
        u, s, v = torch.linalg.svd(weight.float(), full_matrices=False)
        self.u.copy_(u)
        self.s_pre.copy_(s)
        self.v.copy_(v)

    def rotation_step(self):
        """Return R - I, where R is the (k, k) rotation of the top k rows of v."""
        k = self.k_trainable
        step = self.K_vec.new_zeros(k, k)
        step[self.K_triu_idx[0], self.K_triu_idx[1]] = -self.K_vec
        step = step - step.T
        if self.rotation_map == "cayley":
            eye = torch.eye(k, device=step.device, dtype=step.dtype)
            return torch.linalg.solve(eye - step, 2 * step)
        return 2 * step

    def delta(self):
        k = self.k_trainable
        change = self.s * torch.sigmoid(self.gate)
        core = (self.s_pre[:k] + change).unsqueeze(1) * self.rotation_step()
        delta = self.u[:, :k] @ ((core + torch.diag(change)) @ self.v[:k])
        return delta.T if self.wide else delta
