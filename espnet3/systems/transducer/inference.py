"""Speech-to-text with a transducer model of this system."""

from typing import Optional

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from espnet2.asr_transducer.utils import TooShortUttError
from espnet2.text.build_tokenizer import build_tokenizer
from espnet2.text.token_id_converter import TokenIDConverter


class TransducerSpeech2Text:
    """Decode a waveform with any :class:`BaseTransducerSearch`.

    Args:
        model_config: ``model.yaml`` written by the ``train`` stage.
        model_file: Weights, either an averaged ``.pth`` or a ``.ckpt``.
        search: The search algorithm.
        token_type: Tokenizer type; ``None`` leaves ``text`` empty.
        bpemodel: SentencePiece model for ``token_type: bpe``.
        device: Torch device.

    A call returns the hypotheses of one utterance, best first, as
    ``(text, tokens, token_ids, hypothesis)`` tuples; for a list of waveforms
    it returns one such list per waveform. ``text`` is ``None`` with
    ``token_type=None``. An utterance too short for the encoder gets an empty
    list, so check it before indexing.

    Examples:
        >>> asr = TransducerSpeech2Text(  # doctest: +SKIP
        ...     "exp/model.yaml",
        ...     "exp/valid.loss.ave_5best.pth",
        ...     search=LabelLoopingSearch(),
        ...     bpemodel="data/bpe_5000/bpe.model",
        ... )
        >>> nbest = asr(waveform)  # doctest: +SKIP
        >>> text = nbest[0][0] if nbest else ""  # doctest: +SKIP
        >>> batch = asr([waveform, another])  # doctest: +SKIP
        >>> texts = [n[0][0] if n else "" for n in batch]  # doctest: +SKIP

    """

    def __init__(
        self,
        model_config: str,
        model_file: str,
        search,
        token_type: Optional[str] = "bpe",
        bpemodel: Optional[str] = None,
        device: str = "cpu",
    ):
        """Build the model and load its weights."""
        model = instantiate(OmegaConf.load(model_config))
        state = torch.load(model_file, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        if all(key.startswith("model.") for key in state):
            state = {key[len("model.") :]: value for key, value in state.items()}
        model.load_state_dict(state)
        self.model = model.to(device).eval()
        self.device = device
        self.search = search
        self.converter = TokenIDConverter(model.token_list)
        self.tokenizer = (
            None
            if token_type is None
            else build_tokenizer(token_type=token_type, bpemodel=bpemodel)
        )

    @torch.no_grad()
    def __call__(self, speech):
        """Decode one utterance, or a list of them as one batch.

        Args:
            speech: Waveform (S,), or a list of waveforms.

        Returns:
            A list of ``(text, tokens, token_ids, hypothesis)``, best first;
            empty if the utterance is too short for the encoder. For a list of
            waveforms, one such list per waveform.

        """
        batched = isinstance(speech, list)
        waves = [torch.as_tensor(w).float() for w in (speech if batched else [speech])]
        lengths = torch.tensor([len(w) for w in waves], device=self.device)
        padded = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True)
        try:
            encoder_out, encoder_out_lens = self.model.encode(
                padded.to(self.device), lengths
            )
        except TooShortUttError:
            # Raised for the longest waveform, so all of them are too short.
            results = [[] for _ in waves]
        else:
            frames = encoder_out_lens.clamp(0, encoder_out.size(1))
            results = [
                [self._format(hyp) for hyp in hyps] if length else []
                for hyps, length in zip(
                    self.search.search_batch(encoder_out, frames, self.model),
                    frames.tolist(),
                )
            ]
        return results if batched else results[0]

    def _format(self, hyp):
        tokens = self.converter.ids2tokens(hyp.yseq)
        text = None if self.tokenizer is None else self.tokenizer.tokens2text(tokens)
        return (text, tokens, hyp.yseq, hyp)
