#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright 2019 Shigeki Karita
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Unility functions for Transformer."""

import torch


def add_sos_eos(ys_pad, sos, eos, ignore_id, repeat=1):
    """Add <sos> and <eos> labels.

    :param torch.Tensor ys_pad: batch of padded target sequences (B, Lmax)
    :param int sos: index of <sos>
    :param int eos: index of <eos>
    :param int ignore_id: index of padding
    :return: padded tensor (B, Lmax)
    :rtype: torch.Tensor
    :return: padded tensor (B, Lmax)
    :rtype: torch.Tensor
    """
    batch_size = ys_pad.size(0)
    valid_mask = ys_pad != ignore_id
    lengths = valid_mask.sum(dim=1)
    # One host read is required to match pad_list's exact (B, max_len + repeat) shape.
    max_y_len = int(lengths.max().item())
    out_len = max_y_len + repeat

    ys_in_pad = ys_pad.new_full((batch_size, out_len), eos)
    ys_out_pad = ys_pad.new_full((batch_size, out_len), ignore_id)
    if repeat > 0:
        ys_in_pad[:, :repeat] = sos

    if max_y_len > 0:
        valid_pos = valid_mask.cumsum(dim=1) - 1
        invalid_pos = lengths.unsqueeze(1) + (~valid_mask).cumsum(dim=1) - 1
        dst_col = torch.where(valid_mask, valid_pos, invalid_pos)
        packed = ys_pad.new_empty(ys_pad.shape)
        packed.scatter_(1, dst_col, ys_pad)
        tokens = packed[:, :max_y_len]

        out_valid = torch.arange(max_y_len, device=ys_pad.device).unsqueeze(
            0
        ) < lengths.unsqueeze(1)
        ys_in_pad[:, repeat:] = tokens
        ys_in_pad[:, repeat:].masked_fill_(~out_valid, eos)
        ys_out_pad[:, :max_y_len] = tokens

    if repeat > 0:
        eos_cols = lengths.unsqueeze(1) + torch.arange(
            repeat, device=ys_pad.device
        ).unsqueeze(0)
        ys_out_pad.scatter_(1, eos_cols, ys_pad.new_full(eos_cols.shape, eos))

    return ys_in_pad, ys_out_pad
