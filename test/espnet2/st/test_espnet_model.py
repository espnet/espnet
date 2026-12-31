import pytest
import torch

from espnet2.asr.ctc import CTC
from espnet2.asr.decoder.transformer_decoder import (
    TransformerDecoder,
    TransformerMDDecoder,
)
from espnet2.asr.encoder.transformer_encoder import TransformerEncoder
from espnet2.st.espnet_model import ESPnetSTModel

TGT = ["<blank>", "a", "b", "c", "d", "<sos/eos>"]
SRC = ["<blank>", "x", "y", "z", "w", "v", "<sos/eos>"]


def _md_model(ctc_sample_rate, asr_dec_cls=TransformerDecoder):
    """A multi-decoder ST model laid out like the must_c_v2 ctcsamp recipe."""
    enc = TransformerEncoder(
        8, output_size=16, attention_heads=2, linear_units=16, num_blocks=1
    )
    md_enc = TransformerEncoder(
        16,
        output_size=16,
        attention_heads=2,
        linear_units=16,
        num_blocks=1,
        input_layer=None,
    )
    dec = TransformerMDDecoder(
        len(TGT), 16, attention_heads=2, linear_units=16, num_blocks=1
    )
    asr_kwargs = {}
    if asr_dec_cls is TransformerMDDecoder:
        # The ASR decoder is not given the speech, so no speech attention.
        asr_kwargs["use_speech_attn"] = False
    asr_dec = asr_dec_cls(
        len(SRC), 16, attention_heads=2, linear_units=16, num_blocks=1, **asr_kwargs
    )
    return ESPnetSTModel(
        vocab_size=len(TGT),
        token_list=TGT,
        frontend=None,
        specaug=None,
        normalize=None,
        preencoder=None,
        encoder=enc,
        hier_encoder=None,
        md_encoder=md_enc,
        extra_mt_encoder=None,
        postencoder=None,
        decoder=dec,
        extra_asr_decoder=asr_dec,
        extra_mt_decoder=None,
        ctc=CTC(len(SRC), 16),
        st_ctc=CTC(len(TGT), 16),
        st_joint_network=None,
        src_vocab_size=len(SRC),
        src_token_list=SRC,
        asr_weight=0.3,
        mtlalpha=0.3,
        st_mtlalpha=0.3,
        ctc_sample_rate=ctc_sample_rate,
        report_bleu=False,
        report_cer=False,
        report_wer=False,
    )


def _fix_ctc_path(model, path):
    """Make the ASR CTC predict ``path`` frame by frame for every utterance."""
    path = torch.tensor(path)
    model.ctc.argmax = lambda h: path.repeat(h.size(0), 1)[:, : h.size(1)]


def _spy_asr_decoder(model):
    seen = {}
    forward = model.extra_asr_decoder.forward

    def spy(hs, hlens, ys_in, ys_in_lens, **kwargs):
        seen["ys_in"] = ys_in.clone()
        seen["ys_in_lens"] = ys_in_lens.clone()
        return forward(hs, hlens, ys_in, ys_in_lens, **kwargs)

    model.extra_asr_decoder.forward = spy
    return seen


def test_ctc_sampling_feeds_the_ctc_hypothesis_to_the_asr_decoder():
    torch.manual_seed(0)
    model = _md_model(ctc_sample_rate=1.0)
    model.train()
    # Utterance 0 has 6 valid frames, utterance 1 has 4; frames past the
    # length are padding and their labels must not join the hypothesis.
    _fix_ctc_path(model, [0, 1, 1, 0, 2, 0, 3, 3])
    seen = _spy_asr_decoder(model)

    encoder_out = torch.randn(2, 8, 16)
    encoder_out_lens = torch.tensor([6, 4])
    ref = torch.tensor([[3, 4, 5, 3], [4, 5, -1, -1]])
    ref_lens = torch.tensor([4, 2])
    out = model._calc_asr_att_loss(
        encoder_out, encoder_out_lens, ref, ref_lens, return_hs=True
    )

    sos = len(SRC) - 1  # <sos/eos>, also add_sos_eos pads the input with it
    assert seen["ys_in"].tolist() == [[sos, 1, 2], [sos, 1, sos]]
    assert seen["ys_in_lens"].tolist() == [3, 2]
    hs_dec_asr, dec_asr_lengths = out[4], out[5]
    assert hs_dec_asr.shape[1] == 3
    assert dec_asr_lengths.tolist() == [3, 2]


def test_ctc_sampling_falls_back_to_the_reference_for_an_empty_hypothesis():
    torch.manual_seed(0)
    model = _md_model(ctc_sample_rate=1.0)
    model.train()
    _fix_ctc_path(model, [0, 0, 0, 0, 2, 2, 0, 0])
    seen = _spy_asr_decoder(model)

    encoder_out = torch.randn(2, 8, 16)
    encoder_out_lens = torch.tensor([8, 3])
    ref = torch.tensor([[3, 4, 5, 3], [4, 5, -1, -1]])
    ref_lens = torch.tensor([4, 2])
    model._calc_asr_att_loss(
        encoder_out, encoder_out_lens, ref, ref_lens, return_hs=True
    )

    sos = len(SRC) - 1  # <sos/eos>, also add_sos_eos pads the input with it
    assert seen["ys_in"].tolist() == [[sos, 2, sos], [sos, 4, 5]]
    assert seen["ys_in_lens"].tolist() == [2, 3]


# transformer_md is also registered as an extra_asr_decoder; its return_hs
# form is (x, olens, hs) rather than ((x, hs), olens).
@pytest.mark.parametrize("asr_dec_cls", [TransformerDecoder, TransformerMDDecoder])
@pytest.mark.parametrize("ctc_sample_rate", [0.0, 1.0])
def test_multi_decoder_forward_with_ctc_sampling(ctc_sample_rate, asr_dec_cls):
    torch.manual_seed(0)
    model = _md_model(ctc_sample_rate, asr_dec_cls)
    model.train()
    _fix_ctc_path(model, [0, 1, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

    speech = torch.randn(2, 16, 8)
    speech_lengths = torch.tensor([16, 12])
    text = torch.tensor([[1, 2, 3], [2, 4, -1]])
    text_lengths = torch.tensor([3, 2])
    src_text = torch.tensor([[3, 4, 5, 3, 1], [4, 5, -1, -1, -1]])
    src_text_lengths = torch.tensor([5, 2])
    loss, *_ = model(
        speech,
        speech_lengths,
        text,
        text_lengths,
        src_text=src_text,
        src_text_lengths=src_text_lengths,
    )
    assert torch.isfinite(loss)
    loss.backward()
    # DDP needs a gradient for every parameter, also on a sampled step.
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert no_grad == []
