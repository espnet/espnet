"""CPU tests for the segment loop of inference() in speechlm/lm/parallel.py."""

from types import SimpleNamespace

import pytest
import torch
import transformers

from espnet2.speechlm.model.speechlm.lm.parallel import build_parallel_hf_class

VOCAB = ["<|pad|>", "<|eos|>", "<|eot|>", "<|text|>", "<|audio|>"]
EOS, EOT, TEXT = 1, 2, 3


@pytest.mark.parametrize(
    "modalities,endings,expected",
    [
        (["text"], [EOT, EOS], ["text"]),
        (["text", "audio"], [EOS, EOT, EOS], ["text", "audio"]),
        ([], [EOT, EOS], ["text", "text"]),
    ],
)
def test_inference_stops_after_requested_modalities(
    moe_model, monkeypatch, modalities, endings, expected
):
    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", lambda *a, **kw: moe_model.config
    )
    model_class = build_parallel_hf_class("local")

    # Automatic mode reads the next modality from these logits: always text.
    logits = torch.zeros(1, 1, 1, len(VOCAB))
    logits[..., TEXT] = 1.0
    segments = iter([torch.tensor([[0], [end]]) for end in endings])
    io = SimpleNamespace(decode_batch=lambda seq, lengths: seq)
    # Only the segment loop runs for real; each segment ends as scripted.
    model = SimpleNamespace(
        vocab=VOCAB,
        vocab_intervals={"text": [(0, 1)], "discrete_audio": [(0, 1)]},
        multimodal_io_dict={"text": io, "discrete_audio": io},
        eos_token_id=EOS,
        eot_token_id=EOT,
        assistant_token=None,
        text_token=None,
        audio_token=None,
        modality_mask=None,
        text_mask=None,
        audio_mask=None,
        _embed=lambda input_ids, kwargs: None,
        _step=lambda **kwargs: (logits, None),
        inference_segment=lambda **kwargs: ([next(segments)], None, None),
    )

    config = {"enforce_modality": modalities, "text": {}, "audio": {}}
    messages, _ = model_class.inference(model, config)

    assert [modality for _, modality, _ in messages] == expected
