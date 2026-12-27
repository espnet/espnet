"""Permutation-invariant attention loss over the order of the target tokens."""

import itertools

import torch

from espnet2.asr.decoder.linear_decoder import LinearDecoder
from espnet2.legacy.nets.pytorch_backend.nets_utils import th_accuracy
from espnet2.legacy.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos


def check_pit_att_options(ctc_weight, joint_network, decoder, lang_token_id):
    """Reject the ESPnetASRModel options that max_pit_tokens does not support."""
    if ctc_weight != 0.0:
        raise ValueError("max_pit_tokens is attention-only: set ctc_weight=0")
    if joint_network is not None:
        raise ValueError("max_pit_tokens does not support a transducer")
    if isinstance(decoder, LinearDecoder):
        raise ValueError("max_pit_tokens does not support LinearDecoder")
    if lang_token_id != -1:
        raise ValueError("max_pit_tokens does not support lang_token_id")


def pit_att_loss(
    model,
    encoder_out: torch.Tensor,
    encoder_out_lens: torch.Tensor,
    ys_pad: torch.Tensor,
    ys_pad_lens: torch.Tensor,
):
    """Attention loss of ESPnetASRModel, minimized over the target token order.

    The loss of each utterance is the minimum over all orders of its target
    tokens (one teacher-forced decoder pass per distinct order), so it suits
    short unordered targets such as language-ID sequences. Accuracy and error
    rates use the chosen order.

    Args:
        model: ESPnetASRModel with max_pit_tokens set. Targets longer than
            max_pit_tokens raise an error since the number of decoder passes
            grows factorially.
        encoder_out: (Batch, Length, Dim)
        encoder_out_lens: (Batch,)
        ys_pad: (Batch, Length)
        ys_pad_lens: (Batch,)

    Returns:
        loss_att, acc_att, cer_att, wer_att as ESPnetASRModel._calc_att_loss.
    """
    max_len = int(ys_pad_lens.max())
    if max_len > model.max_pit_tokens:
        raise ValueError(
            f"Target of length {max_len} exceeds max_pit_tokens="
            f"{model.max_pit_tokens}"
        )
    criterion = model.criterion_att

    # 1. Loss for the given order
    ys_in_pad, ys_out_pad = add_sos_eos(ys_pad, model.sos, model.eos, model.ignore_id)
    decoder_out, _ = model.decoder(
        encoder_out, encoder_out_lens, ys_in_pad, ys_pad_lens + 1
    )
    best_loss = _per_sample_loss(criterion, decoder_out, ys_out_pad)

    # 2. Keep, per utterance, the order with the lowest loss
    best_ys_pad = ys_pad
    for perm in itertools.permutations(range(max_len)):
        moved = [i for i, j in enumerate(perm) if i != j]
        if not moved:
            continue
        perm_ys_pad = ys_pad.clone()
        perm_ys_pad[:, :max_len] = ys_pad[:, list(perm)]
        # Reorder only within each utterance and skip orders that give
        # the same sequence (e.g. two identical tokens)
        valid = (ys_pad_lens > moved[-1]) & (perm_ys_pad != ys_pad).any(dim=1)
        if not bool(valid.any()):
            continue
        perm_ys_in_pad, perm_ys_out_pad = add_sos_eos(
            perm_ys_pad, model.sos, model.eos, model.ignore_id
        )
        perm_decoder_out, _ = model.decoder(
            encoder_out, encoder_out_lens, perm_ys_in_pad, ys_pad_lens + 1
        )
        perm_loss = _per_sample_loss(criterion, perm_decoder_out, perm_ys_out_pad)
        better = valid & (perm_loss < best_loss)
        best_loss = torch.where(better, perm_loss, best_loss)
        decoder_out = torch.where(better[:, None, None], perm_decoder_out, decoder_out)
        best_ys_pad = torch.where(better[:, None], perm_ys_pad, best_ys_pad)
        ys_out_pad = torch.where(better[:, None], perm_ys_out_pad, ys_out_pad)

    # 3. Reduce as LabelSmoothingLoss does
    if criterion.normalize_length:
        denom = (ys_out_pad != model.ignore_id).sum().clamp(min=1)
        loss_att = best_loss.sum() / denom
    else:
        loss_att = best_loss.mean()
    acc_att = th_accuracy(
        decoder_out.view(-1, model.vocab_size),
        ys_out_pad,
        ignore_label=model.ignore_id,
    )

    # Compute cer/wer using attention-decoder
    if model.training or model.error_calculator is None:
        cer_att, wer_att = None, None
    else:
        ys_hat = decoder_out.argmax(dim=-1)
        cer_att, wer_att = model.error_calculator(ys_hat.cpu(), best_ys_pad.cpu())

    return loss_att, acc_att, cer_att, wer_att


def _per_sample_loss(criterion, decoder_out: torch.Tensor, target: torch.Tensor):
    """Return the unreduced LabelSmoothingLoss of each utterance."""
    batch_size, maxlen, vocab_size = decoder_out.size()
    x = decoder_out.reshape(-1, vocab_size)
    target = target.reshape(-1)
    with torch.no_grad():
        true_dist = x.clone()
        true_dist.fill_(criterion.smoothing / (criterion.size - 1))
        ignore = target == criterion.padding_idx
        target = target.masked_fill(ignore, 0)
        true_dist.scatter_(1, target.unsqueeze(1), criterion.confidence)
    kl = criterion.criterion(torch.log_softmax(x, dim=1), true_dist)
    token_loss = kl.masked_fill(ignore.unsqueeze(1), 0).sum(dim=1)
    return token_loss.reshape(batch_size, maxlen).sum(dim=1)
