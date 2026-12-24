"""Batched greedy search with label-looping and windowed inference.

Label-looping (Bataev et al., 2024, arXiv:2406.06220) loops over labels rather
than frames, so the prediction network runs once per label for the whole
batch. WIND (Xu et al., 2025, arXiv:2505.13765) lets the joint network look at
several frames at once while searching for the next non-blank label.
"""

from typing import List

import torch

from espnet2.asr_transducer.decoder.rnn_decoder import RNNDecoder
from espnet2.asr_transducer.decoder.stateless_decoder import StatelessDecoder
from espnet3.systems.transducer.src.search.base import Hypothesis, TransducerSearch


def _predict(decoder, labels, state):
    """Advance the prediction network by one label for every utterance."""
    embedded = decoder.embed(labels[:, None])
    if isinstance(decoder, StatelessDecoder):
        return embedded[:, 0], None
    output, state = decoder.rnn_forward(embedded, state)
    return output[:, 0], state


class LabelLoopingSearch(TransducerSearch):
    """Greedy search over a batch, for RNN-T and TDT models.

    It returns the labels and scores of :class:`GreedySearch` (or
    :class:`TDTGreedySearch` for a TDT model). ``max_symbols_per_frame`` is not
    part of the papers; it matches those searches and guarantees termination.

    Args:
        window: Frames the joint network sees at once (WIND). 1 is plain
            label-looping. TDT models jump by their durations and need 1.
        max_symbols_per_frame: Labels emitted on one frame before moving on.

    Raises:
        ValueError: If ``window`` is below 1.

    """

    def __init__(self, window: int = 1, max_symbols_per_frame: int = 10):
        """Store the settings."""
        if window < 1:
            raise ValueError(f"window must be positive: {window}")
        self.window = window
        self.max_symbols_per_frame = max_symbols_per_frame

    def __call__(self, encoder_out: torch.Tensor, model) -> List[Hypothesis]:
        """Return the hypothesis of one utterance."""
        lengths = torch.tensor([len(encoder_out)], device=encoder_out.device)
        return self.batch(encoder_out[None], lengths, model)[0]

    def batch(
        self, encoder_out: torch.Tensor, lengths: torch.Tensor, model
    ) -> List[List[Hypothesis]]:
        """Decode a padded batch.

        Args:
            encoder_out: (B, T, D_enc)
            lengths: Number of frames of each utterance. (B,)
            model: The model that produced ``encoder_out``.

        Returns:
            One list holding the hypothesis of each utterance.

        Raises:
            ValueError: If the model or its decoder cannot be decoded this way.

        """
        durations = None
        if model.joint_loss_name is not None:
            durations = getattr(model.losses[model.joint_loss_name], "durations", None)
            if durations is None:
                raise ValueError("Unknown extra joint outputs")
            if self.window != 1:
                raise ValueError("window must be 1 for a TDT model")
        decoder = model.decoder
        if not isinstance(decoder, (RNNDecoder, StatelessDecoder)):
            raise ValueError(f"Unsupported decoder: {type(decoder).__name__}")

        device = encoder_out.device
        batch, vocab = encoder_out.size(0), model.vocab_size
        decoder.set_device(device)
        rows = torch.arange(batch, device=device)[:, None]
        offsets = torch.arange(self.window, device=device)
        duration_table = (
            None if durations is None else torch.tensor(durations, device=device)
        )
        frame = torch.zeros(batch, dtype=torch.long, device=device)
        symbols = torch.zeros_like(frame)
        score = torch.zeros(batch, dtype=torch.float64, device=device)
        output, state = _predict(
            decoder, torch.zeros_like(frame), decoder.init_state(batch)
        )
        emissions = []

        active = frame < lengths
        while active.any():
            # Find the next label of every active utterance. The prediction
            # network does not run here.
            labels = torch.zeros_like(frame)
            jump = torch.zeros_like(frame)  # frames moved by that label (TDT)
            searching = active
            while searching.any():
                positions = frame[:, None] + offsets
                valid = positions < lengths[:, None]
                frames = encoder_out[rows, positions.clamp(max=encoder_out.size(1) - 1)]
                logits = model.joint_network(
                    frames.unsqueeze(2), output[:, None, None]
                )[:, :, 0]
                value, token = logits[..., :vocab].log_softmax(-1).max(-1)

                if durations is None:
                    # Skip the leading blanks of the window, take the label.
                    nonblank = (token != 0) & valid
                    found = searching & nonblank.any(1)
                    first = nonblank.int().argmax(1)
                    skipped = torch.where(found, first, valid.sum(1))
                    blanks = (offsets < skipped[:, None]) & searching[:, None]
                    score += (value * blanks).sum(1)
                    score += torch.where(found, value[rows[:, 0], first], 0)
                    labels = torch.where(found, token[rows[:, 0], first], labels)
                    step = torch.where(searching, skipped, 0)
                else:
                    token, value = token[:, 0], value[:, 0]
                    log_probs = logits[:, 0, vocab:].log_softmax(-1)
                    if 0 in durations:
                        log_probs[token == 0, durations.index(0)] = float("-inf")
                    duration_value, index = log_probs.max(-1)
                    found = searching & (token != 0)
                    score += torch.where(searching, value + duration_value, 0)
                    labels = torch.where(found, token, labels)
                    step = torch.where(searching, duration_table[index], 0)
                    jump = torch.where(found, step, jump)

                frame = frame + step
                symbols = torch.where(step > 0, 0, symbols)
                searching = searching & ~found & (frame < lengths)

            # Every utterance that is still running has found one label.
            emitted = labels != 0
            if not emitted.any():
                break
            emissions.append(labels)
            # A label that jumped ahead (TDT) does not count for the new frame.
            # For RNN-T `jump` stays 0: a label never moves the frame.
            stayed = emitted & (jump == 0)
            symbols = symbols + stayed
            full = symbols >= self.max_symbols_per_frame
            frame = frame + full
            symbols = torch.where(full, 0, symbols)
            output, state = _predict(decoder, labels, state)
            active = frame < lengths

        table = (
            torch.stack(emissions, dim=1).tolist()
            if emissions
            else [[] for _ in range(batch)]
        )
        return [
            [Hypothesis([label for label in row if label], value)]
            for row, value in zip(table, score.tolist())
        ]
