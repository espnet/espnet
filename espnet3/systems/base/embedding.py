"""Token embedding utilities shared by ESPnet3 systems."""

import torch
from torch import nn


def expand_embedding(
    embedding: nn.Embedding, position: int, count: int
) -> nn.Embedding:
    """Insert initialized rows while preserving existing tokens and their settings."""
    padding_idx = embedding.padding_idx
    if padding_idx is not None and padding_idx >= position:
        padding_idx += count

    expanded = nn.Embedding(
        embedding.num_embeddings + count,
        embedding.embedding_dim,
        padding_idx=padding_idx,
        max_norm=embedding.max_norm,
        norm_type=embedding.norm_type,
        scale_grad_by_freq=embedding.scale_grad_by_freq,
        sparse=embedding.sparse,
        device=embedding.weight.device,
        dtype=embedding.weight.dtype,
    )
    with torch.no_grad():
        expanded.weight[:position].copy_(embedding.weight[:position])
        expanded.weight[position + count :].copy_(embedding.weight[position:])
    expanded.requires_grad_(embedding.weight.requires_grad)
    return expanded.train(embedding.training)
