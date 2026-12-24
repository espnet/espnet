"""Greedy search for RNN-T and TDT models."""

from typing import List

import torch

from espnet3.systems.transducer.src.search.base import Hypothesis, TransducerSearch


def _start(model, device):
    """Initialize the prediction network with a blank."""
    model.decoder.set_device(device)
    model.decoder.score_cache = {}
    return model.decoder.score([0], model.decoder.init_state(1))


class GreedySearch(TransducerSearch):
    """Frame-synchronous greedy search for an RNN-T model.

    Args:
        max_symbols_per_frame: Labels emitted on one frame before moving on.

    """

    def __init__(self, max_symbols_per_frame: int = 10):
        """Store the limit."""
        self.max_symbols_per_frame = max_symbols_per_frame

    def __call__(self, encoder_out: torch.Tensor, model) -> List[Hypothesis]:
        """Return the greedy hypothesis."""
        if model.joint_loss_name is not None:
            raise ValueError("Use TDTGreedySearch for a model with a duration head")
        decoder_out, state = _start(model, encoder_out.device)
        yseq, score = [0], 0.0
        for frame in encoder_out:
            for _ in range(self.max_symbols_per_frame):
                log_probs = model.joint_network(frame, decoder_out).log_softmax(-1)
                value, token = log_probs.max(dim=-1)
                score += value.item()
                if token.item() == 0:
                    break
                yseq.append(token.item())
                decoder_out, state = model.decoder.score(yseq, state)
        return [Hypothesis(yseq[1:], score)]


class TDTGreedySearch(TransducerSearch):
    """Greedy search for a TDT model: skip the predicted number of frames.

    The paper does not say what to do when the best duration is 0. Here a blank
    takes its best non-zero duration, and after ``max_symbols_per_frame``
    labels on one frame the search moves on by one.

    Args:
        max_symbols_per_frame: Labels emitted on one frame before moving on.

    """

    def __init__(self, max_symbols_per_frame: int = 10):
        """Store the limit."""
        self.max_symbols_per_frame = max_symbols_per_frame

    def __call__(self, encoder_out: torch.Tensor, model) -> List[Hypothesis]:
        """Return the greedy hypothesis."""
        if model.joint_loss_name is None or not hasattr(
            model.losses[model.joint_loss_name], "durations"
        ):
            raise ValueError("TDTGreedySearch needs a model trained with TDTLoss")
        durations = model.losses[model.joint_loss_name].durations
        vocab = model.vocab_size

        decoder_out, state = _start(model, encoder_out.device)
        yseq, score, t, symbols = [0], 0.0, 0, 0
        while t < len(encoder_out):
            logits = model.joint_network(encoder_out[t], decoder_out).view(-1)
            value, token = logits[:vocab].log_softmax(-1).max(dim=-1)
            duration_log_probs = logits[vocab:].log_softmax(-1)
            if token.item() == 0 and 0 in durations:
                duration_log_probs[durations.index(0)] = float("-inf")
            duration_value, index = duration_log_probs.max(dim=-1)
            score += value.item() + duration_value.item()
            step = durations[index.item()]

            if token.item() != 0:
                yseq.append(token.item())
                decoder_out, state = model.decoder.score(yseq, state)
                if step == 0:
                    symbols += 1
                    step = int(symbols >= self.max_symbols_per_frame)
            if step:
                symbols = 0
            t += step
        return [Hypothesis(yseq[1:], score)]
