"""Token embedding utilities shared by ESPnet3 systems."""

import torch
from torch import nn


def expand_embedding(
    embedding: nn.Embedding, position: int, count: int
) -> nn.Embedding:
    """Insert initialized rows while preserving existing tokens and their settings.

    The new rows share ``requires_grad`` with the existing rows. If ``embedding`` is
    frozen, the new rows keep their random initial values during training. Call
    ``requires_grad_(True)`` on the returned embedding to train them; this also
    makes the existing rows trainable.

    Args:
        embedding: Embedding to expand. It is not modified.
        position: Row index at which the new rows are inserted.
        count: Number of rows to insert.

    Returns:
        nn.Embedding: New embedding with ``count`` additional rows.
    """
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
