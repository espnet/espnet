"""Beam searches of ESPnet2 behind the transducer search interface."""

from typing import List

import torch

from espnet2.asr_transducer.beam_search_transducer import BeamSearchTransducer
from espnet3.systems.transducer.src.search.base import BaseTransducerSearch, Hypothesis


class BeamSearch(BaseTransducerSearch):
    """``default``, ``tsd`` or ``maes`` beam search of ESPnet2.

    These know nothing about durations, so they apply to RNN-T models only.
    They decode one hypothesis at a time in Python and have not been optimized
    for speed. ``alsd`` is not offered, as it gave more errors than greedy
    search.

    Args:
        search_type: Algorithm name of ``BeamSearchTransducer``.
        beam_size: Size of the beam.
        kwargs: Other arguments of ``BeamSearchTransducer``, such as ``nstep``.

    Raises:
        ValueError: If ``search_type`` is not supported.

    Examples:
        >>> BeamSearch("tsd", beam_size=4).options["beam_size"]
        4

    """

    def __init__(self, search_type: str = "default", beam_size: int = 5, **kwargs):
        """Store the arguments."""
        if search_type not in ("default", "tsd", "maes"):
            raise ValueError(f"Unsupported search_type: {search_type}")
        self.options = dict(search_type=search_type, beam_size=beam_size, **kwargs)

    def __call__(self, encoder_out: torch.Tensor, model) -> List[Hypothesis]:
        """Decode one utterance.

        Args:
            encoder_out: Encoder outputs. (T, D_enc)
            model: The :class:`TransducerModel` that produced them.

        Returns:
            The n-best hypotheses, best first.

        Raises:
            ValueError: If the model has a duration head.

        """
        if model.joint_loss_name is not None:
            raise ValueError("ESPnet2 beam search cannot decode a duration head")
        model.decoder.set_device(encoder_out.device)
        search = BeamSearchTransducer(
            model.decoder, model.joint_network, **self.options
        )
        search.reset_cache()
        # The first entry of yseq is the initial blank.
        return [Hypothesis(h.yseq[1:], float(h.score)) for h in search(encoder_out)]
