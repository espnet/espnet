"""Unit tests for the PhoneticXeus backend model.

Builds a tiny stand-in architecture (small frontend/encoder dims, a single
encoder block, no InterCTC) so these run without downloading the real
published checkpoint; ``hf_hub_download`` is monkeypatched to read a local
file instead.

# Test Case Summary
| Test | Description |
|---|---|
| test_load_vocab_orders_tokens_by_id | Vocab is ordered by id, not insertion |
| test_load_vocab_passes_revision_through | ``revision`` reaches the download |
| test_init_downloads_vocab_and_weights_with_revision | Both downloads pin revision |
| test_init_round_trips_its_own_state_dict | A matching checkpoint loads cleanly |
| test_load_weights_unwraps_a_lightning_checkpoint | A wrapped checkpoint unwraps |
| test_load_weights_rejects_a_missing_key | A missing key raises, not a partial load |
| test_load_weights_rejects_an_unexpected_key | An extra key raises, not a partial load|
| test_encode_output_shape | ``encode()`` returns one vector per frame |
| test_forward_ctc_greedy_decode_rule | Greedy decode matches the rule |
| test_forward_accepts_1d_numpy_input | ``forward()`` accepts a 1-D waveform |
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest
import torch

import espnet3.systems.pr.src.phonetic_xeus as phonetic_xeus
from espnet3.systems.pr.src.phonetic_xeus import PhoneticXeus, _load_vocab

_TOKEN_LIST = ["<blank>", "a", "b", "<unk>"]

_FRONTEND_CONF = dict(
    norm_mode="layer_norm",
    conv_mode="standard",
    bias=True,
    shapes=[(4, 3, 2)],
    fs=16000,
    normalize_audio=True,
    normalize_output=False,
)
_ENCODER_CONF = dict(
    output_size=4,
    attention_heads=1,
    attention_layer_type="selfattn",
    pos_enc_layer_type="abs_pos",
    cgmlp_linear_units=8,
    cgmlp_conv_kernel=3,
    use_linear_after_conv=False,
    gate_activation="identity",
    num_blocks=1,
    dropout_rate=0.0,
    positional_dropout_rate=0.0,
    attention_dropout_rate=0.0,
    input_layer=None,
    linear_units=8,
    positionwise_layer_type="linear",
    macaron_ffn=False,
    use_ffn=False,
    merge_conv_kernel=3,
)
_CTC_CONF = dict(dropout_rate=0.0, ctc_type="builtin", zero_infinity=True)

# Captured before any test monkeypatches ``PhoneticXeus._load_weights`` to a
# no-op, so tests that want the real loading logic can still reach it.
_REAL_LOAD_WEIGHTS = PhoneticXeus._load_weights


def _build(
    monkeypatch, *, vocab: List[str] = _TOKEN_LIST, revision=None
) -> PhoneticXeus:
    """Build a tiny PhoneticXeus with weight loading stubbed out."""
    monkeypatch.setattr(
        phonetic_xeus, "_load_vocab", lambda model_id, revision=None: vocab
    )
    monkeypatch.setattr(PhoneticXeus, "_load_weights", lambda self, *a, **k: None)
    return PhoneticXeus(
        model_id="dummy",
        frontend_conf=_FRONTEND_CONF,
        preencoder_output_size=_ENCODER_CONF["output_size"],
        encoder_conf=_ENCODER_CONF,
        interctc_layer_idx=[],
        interctc_use_conditioning=False,
        ctc_conf=_CTC_CONF,
        device="cpu",
        revision=revision,
    )


def test_load_vocab_orders_tokens_by_id(tmp_path: Path, monkeypatch):
    # Deliberately out of insertion order: id 2 is written before id 0.
    vocab_path = tmp_path / "ipa_vocab.json"
    vocab_path.write_text('{"b": 2, "<blank>": 0, "a": 1}', encoding="utf-8")
    monkeypatch.setattr(
        phonetic_xeus, "hf_hub_download", lambda *a, **k: str(vocab_path)
    )

    assert _load_vocab("dummy") == ["<blank>", "a", "b"]


def test_load_vocab_passes_revision_through(tmp_path: Path, monkeypatch):
    vocab_path = tmp_path / "ipa_vocab.json"
    vocab_path.write_text('{"<blank>": 0}', encoding="utf-8")
    seen = {}

    def fake_download(model_id, filename, revision=None):
        seen["revision"] = revision
        return str(vocab_path)

    monkeypatch.setattr(phonetic_xeus, "hf_hub_download", fake_download)

    _load_vocab("dummy", revision="abc123")

    assert seen["revision"] == "abc123"


def test_init_downloads_vocab_and_weights_with_revision(monkeypatch):
    seen_revisions = []

    def fake_load_vocab(model_id, revision=None):
        seen_revisions.append(("vocab", revision))
        return _TOKEN_LIST

    def fake_load_weights(self, model_id, revision=None):
        seen_revisions.append(("weights", revision))

    monkeypatch.setattr(phonetic_xeus, "_load_vocab", fake_load_vocab)
    monkeypatch.setattr(PhoneticXeus, "_load_weights", fake_load_weights)

    PhoneticXeus(
        model_id="dummy",
        frontend_conf=_FRONTEND_CONF,
        preencoder_output_size=_ENCODER_CONF["output_size"],
        encoder_conf=_ENCODER_CONF,
        interctc_layer_idx=[],
        interctc_use_conditioning=False,
        ctc_conf=_CTC_CONF,
        device="cpu",
        revision="pinned-rev",
    )

    assert seen_revisions == [("vocab", "pinned-rev"), ("weights", "pinned-rev")]


def test_init_round_trips_its_own_state_dict(tmp_path: Path, monkeypatch):
    # A checkpoint saved from one instance must load cleanly into a fresh one
    # with the same architecture -- this is what the published checkpoint is
    # expected to satisfy.
    template = _build(monkeypatch)
    checkpoint_path = tmp_path / "phoneticxeus_state_dict.pt"
    torch.save(template.state_dict(), checkpoint_path)

    monkeypatch.setattr(
        phonetic_xeus, "_load_vocab", lambda model_id, revision=None: _TOKEN_LIST
    )
    monkeypatch.setattr(
        phonetic_xeus, "hf_hub_download", lambda *a, **k: str(checkpoint_path)
    )
    # _build() stubbed _load_weights to a no-op for `template`; undo that so
    # this construction exercises the real loading path.
    monkeypatch.setattr(PhoneticXeus, "_load_weights", _REAL_LOAD_WEIGHTS)

    model = PhoneticXeus(
        model_id="dummy",
        frontend_conf=_FRONTEND_CONF,
        preencoder_output_size=_ENCODER_CONF["output_size"],
        encoder_conf=_ENCODER_CONF,
        interctc_layer_idx=[],
        interctc_use_conditioning=False,
        ctc_conf=_CTC_CONF,
        device="cpu",
    )

    for key, value in template.state_dict().items():
        assert torch.equal(model.state_dict()[key], value)


def test_load_weights_unwraps_a_lightning_checkpoint(tmp_path: Path, monkeypatch):
    template = _build(monkeypatch)
    wrapped = {
        "state_dict": {f"net.{k}": v for k, v in template.state_dict().items()}
        | {"optimizer_state": "not a model weight"},
    }
    checkpoint_path = tmp_path / "phoneticxeus_state_dict.pt"
    torch.save(wrapped, checkpoint_path)
    monkeypatch.setattr(
        phonetic_xeus, "hf_hub_download", lambda *a, **k: str(checkpoint_path)
    )

    model = _build(monkeypatch)
    _REAL_LOAD_WEIGHTS(model, "dummy")

    for key, value in template.state_dict().items():
        assert torch.equal(model.state_dict()[key], value)


def test_load_weights_rejects_a_missing_key(tmp_path: Path, monkeypatch):
    template = _build(monkeypatch)
    state_dict = template.state_dict()
    del state_dict[next(iter(state_dict))]
    checkpoint_path = tmp_path / "phoneticxeus_state_dict.pt"
    torch.save(state_dict, checkpoint_path)
    monkeypatch.setattr(
        phonetic_xeus, "hf_hub_download", lambda *a, **k: str(checkpoint_path)
    )

    model = _build(monkeypatch)
    with pytest.raises(RuntimeError, match="does not match the rebuilt architecture"):
        _REAL_LOAD_WEIGHTS(model, "dummy")


def test_load_weights_rejects_an_unexpected_key(tmp_path: Path, monkeypatch):
    template = _build(monkeypatch)
    state_dict = dict(template.state_dict())
    state_dict["not_a_real_param"] = torch.zeros(1)
    checkpoint_path = tmp_path / "phoneticxeus_state_dict.pt"
    torch.save(state_dict, checkpoint_path)
    monkeypatch.setattr(
        phonetic_xeus, "hf_hub_download", lambda *a, **k: str(checkpoint_path)
    )

    model = _build(monkeypatch)
    with pytest.raises(RuntimeError, match="does not match the rebuilt architecture"):
        _REAL_LOAD_WEIGHTS(model, "dummy")


def test_encode_output_shape(monkeypatch):
    model = _build(monkeypatch)
    speech = torch.randn(1, 1600)
    lengths = torch.tensor([1600])

    out = model.encode(speech, lengths)

    assert out.dim() == 3
    assert out.size(0) == 1
    assert out.size(2) == _ENCODER_CONF["output_size"]


class _FixedLogits(torch.nn.Module):
    """Stand-in for ``ctc.ctc_lo`` that ignores its input and emits chosen ids."""

    def __init__(self, ids: List[int], odim: int):
        super().__init__()
        self.ids = ids
        self.odim = odim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.full((x.size(0), len(self.ids), self.odim), -10.0)
        for t, token_id in enumerate(self.ids):
            out[:, t, token_id] = 10.0
        return out


def test_forward_ctc_greedy_decode_rule(monkeypatch):
    model = _build(monkeypatch)
    # blank=0, a=1, b=2, <unk>=3. After collapsing adjacent repeats and
    # dropping blanks this is a, b, <unk>, a: the hyp drops the bracketed
    # token but the raw `tokens` field keeps it.
    ids = [0, 1, 1, 2, 2, 0, 3, 1]
    monkeypatch.setattr(
        model, "encode", lambda speech, lengths: torch.zeros(1, len(ids), 4)
    )
    model.ctc.ctc_lo = _FixedLogits(ids, odim=len(_TOKEN_LIST))

    result = model.forward(torch.randn(1600))

    assert result == {"hyp": "aba", "tokens": "a/b/<unk>/a"}


def test_forward_accepts_1d_numpy_input(monkeypatch):
    import numpy as np

    model = _build(monkeypatch)
    ids = [1, 1]
    monkeypatch.setattr(
        model, "encode", lambda speech, lengths: torch.zeros(1, len(ids), 4)
    )
    model.ctc.ctc_lo = _FixedLogits(ids, odim=len(_TOKEN_LIST))

    result = model.forward(np.zeros(1600, dtype=np.float32))

    assert result == {"hyp": "a", "tokens": "a"}
