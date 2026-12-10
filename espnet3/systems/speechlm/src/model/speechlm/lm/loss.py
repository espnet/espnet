"""Fused linear cross-entropy loss using Liger Kernel.

Replaces the separate matmul + cross_entropy with a single fused kernel
that never materializes the full [B*T, V] logits tensor, saving ~19GB
for typical configurations (32k tokens × 150k vocab).
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    # Keep model/configuration imports usable when the optional CUDA kernel is
    # not installed.  The dependency is required only when a training forward
    # actually computes the fused loss, and tests can still inject a CPU stub.
    from liger_kernel.ops.fused_linear_cross_entropy import (
        LigerFusedLinearCrossEntropyFunction,
    )
except ImportError:  # pragma: no cover - exercised in minimal installations
    LigerFusedLinearCrossEntropyFunction = None
from torch.distributed.tensor import Partial


def memory_efficient_load_balancing_loss(
    gate_logits,
    num_experts=None,
    top_k=2,
):
    """Compute the router loss without allocating token-by-expert one-hot masks.

    Args:
        gate_logits: Tuple of per-layer router logit tensors of shape
            ``[num_tokens, num_experts]``.
        num_experts: Total number of experts in each MoE layer.
        top_k: Number of experts selected per token.

    Returns:
        Scalar load-balancing loss tensor.

    Examples:
        >>> import torch
        >>> gate_logits = (torch.randn(8, 4), torch.randn(8, 4))
        >>> loss = memory_efficient_load_balancing_loss(
        ...     gate_logits, num_experts=4, top_k=2
        ... )
        >>> loss.ndim
        0
    """
    if (
        gate_logits is None
        or not isinstance(gate_logits, tuple)
        or len(gate_logits) == 0
    ):
        return torch.tensor(0.0)

    device = gate_logits[0].device
    total_tokens = 0
    expert_counts = torch.zeros(num_experts, device=device)
    router_prob_sum = torch.zeros(num_experts, device=device)

    for layer_gate in gate_logits:
        total_tokens += layer_gate.shape[0]
        routing_weights = F.softmax(layer_gate, dim=-1, dtype=torch.float)
        _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
        expert_counts = (
            expert_counts
            + torch.bincount(
                selected_experts.reshape(-1), minlength=num_experts
            ).float()
        )
        router_prob_sum = router_prob_sum + routing_weights.sum(dim=0)

    tokens_per_expert = expert_counts / total_tokens
    router_prob_per_expert = router_prob_sum / total_tokens
    return torch.dot(tokens_per_expert, router_prob_per_expert) * num_experts


def fused_cross_entropy_loss(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    lm_head_weight: torch.Tensor,
    multimodal_vocab_range: Optional[Tuple[int, int]],
    num_stream: int,
    training: bool,
    z_loss_weight: float = 1e-5,
    ce_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """Compute cross-entropy loss using Liger's fused linear + CE kernel.

    Uses reduction="sum" with pre-masked targets to work around Liger's
    reduction="none" backward behavior. Two Liger calls: one for stream 0
    (full vocab) and one for streams 1+ (multimodal vocab subset).

    Args:
        hidden_states: [B, T, N, H] — unshifted
        input_ids: [B, T, N] — unshifted
        loss_mask: [B, T, N] — unshifted, float (0/1)
        lm_head_weight: [V, H] — may be DTensor
        multimodal_vocab_range: (mm_start, mm_end) or None
        num_stream: int
        training: bool
        ce_weight: [V] optional per-class weight

    Returns:
        (ce_sum scalar, count scalar, stats dict)
        ce_sum and stats['z_loss'] are raw sums (not divided by count).
        The caller is responsible for normalization.

    Examples:
        >>> import torch
        >>> hidden = torch.randn(2, 5, 1, 16, device="cuda", dtype=torch.bfloat16)
        >>> input_ids = torch.randint(1, 32, (2, 5, 1), device="cuda")
        >>> loss_mask = torch.ones(2, 5, 1, device="cuda")
        >>> weight = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16)
        >>> ce_sum, count, stats = fused_cross_entropy_loss(
        ...     hidden_states=hidden,
        ...     input_ids=input_ids,
        ...     loss_mask=loss_mask,
        ...     lm_head_weight=weight,
        ...     multimodal_vocab_range=None,
        ...     num_stream=1,
        ...     training=True,
        ... )
    """
    if LigerFusedLinearCrossEntropyFunction is None:
        raise ImportError(
            "fused_cross_entropy_loss requires the optional liger-kernel "
            "package. Install the SpeechLM dependencies before training."
        )

    # The fused loss uses the weight without calling lm_head.forward(), so
    # FSDP does not reduce its gradient. Each rank contributes a different
    # local loss: average those contributions over every DP mesh dimension
    # (both replication and sharding for HSDP), matching FSDP's normalization.
    # This backward communicates the full head on every microbatch, even when
    # the trainer defers FSDP all-reduce with set_requires_all_reduce(False).
    if hasattr(lm_head_weight, "full_tensor"):
        lm_head_weight = lm_head_weight.full_tensor(
            grad_placements=[Partial("avg")] * lm_head_weight.device_mesh.ndim
        )
    # The consolidated weight stays in storage dtype (fp32) after full_tensor(),
    # so cast it back to the compute dtype manually. In Liger, using
    # accum_dtype=torch.float32 would improve grad accumulation precision here,
    # but it also allocates a full-size fp32 lm_head grad buffer.
    lm_head_weight = lm_head_weight.to(hidden_states.dtype)

    # Shift for next-token prediction
    hidden_states = hidden_states[:, :-1]
    input_ids = input_ids[:, 1:]
    loss_mask = loss_mask[:, 1:]

    B, T, N, H = hidden_states.shape
    stats = {}

    # ---- Stream 0: full vocabulary ----
    s0_hidden = hidden_states[:, :, 0].reshape(-1, H)
    s0_targets = input_ids[:, :, 0].reshape(-1).clone()
    s0_mask = loss_mask[:, :, 0].reshape(-1)

    # Pre-mask: set ignored positions to ignore_index=0 (pad token)
    s0_targets[s0_mask == 0] = 0

    # Newer Liger versions also return predicted tokens as a fourth output.
    s0_loss, s0_z_loss, s0_acc = LigerFusedLinearCrossEntropyFunction.apply(
        s0_hidden,  # _input: [B*T, H]
        lm_head_weight,  # weight: [V, H]
        s0_targets,  # target: [B*T]
        None,  # bias
        ce_weight,  # ce_weight
        0,  # ignore_index
        z_loss_weight,  # lse_square_scale
        0.0,  # label_smoothing
        "sum",  # reduction
        None,  # softcap
        True,  # return_z_loss
        torch.float32,  # accum_dtype
        False,  # use_token_scaling
        True,  # return_token_accuracy
    )[:3]

    # ---- Streams 1+: multimodal vocab subset (single call) ----
    mm_loss = torch.tensor(0.0, device=hidden_states.device)
    mm_acc = None

    if num_stream > 1 and multimodal_vocab_range is not None:
        mm_start, mm_end = multimodal_vocab_range

        mm_hidden = hidden_states[:, :, 1:].reshape(-1, H)
        mm_targets = input_ids[:, :, 1:].reshape(-1)
        mm_mask = loss_mask[:, :, 1:].reshape(-1)

        # Remap targets to local indices within [mm_start, mm_end)
        valid = (mm_targets >= mm_start) & (mm_targets < mm_end)
        mm_targets_adj = torch.where(
            valid,
            mm_targets - mm_start,
            torch.tensor(-100, device=mm_targets.device),
        )

        # Pre-mask: set ignored positions to -100
        # (can't use 0, it's a valid local index)
        mm_targets_adj[mm_mask == 0] = -100

        mm_ce_weight = ce_weight[mm_start:mm_end] if ce_weight is not None else None

        mm_loss, mm_z_loss, mm_acc = LigerFusedLinearCrossEntropyFunction.apply(
            mm_hidden,  # _input: [B*T*(N-1), H]
            lm_head_weight[mm_start:mm_end],  # weight: [mm_V, H]
            mm_targets_adj,  # target: [B*T*(N-1)]
            None,  # bias
            mm_ce_weight,  # ce_weight
            -100,  # ignore_index
            z_loss_weight,  # lse_square_scale
            0.0,  # label_smoothing
            "sum",  # reduction
            None,  # softcap
            True,  # return_z_loss
            torch.float32,  # accum_dtype
            False,  # use_token_scaling
            True,  # return_token_accuracy
        )[:3]

    # ---- Combine ----
    count = (loss_mask[:, :, 0] != 0).float().sum()
    ce_loss = (s0_loss + mm_loss).float()

    # ---- Accuracy stats ----
    stats["z_loss"] = s0_z_loss.float()
    stats["z_loss_s0"] = (
        s0_z_loss.float() / z_loss_weight if z_loss_weight else s0_z_loss.float()
    )
    if num_stream > 1 and multimodal_vocab_range is not None:
        stats["z_loss"] = stats["z_loss"] + mm_z_loss.float()
        stats["z_loss_mm"] = (
            mm_z_loss.float() / z_loss_weight if z_loss_weight else mm_z_loss.float()
        )
    if s0_acc is not None:
        stats["acc_layer0"] = s0_acc * count

    return ce_loss, count, stats
