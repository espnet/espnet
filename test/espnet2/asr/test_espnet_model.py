from functools import partial
from types import SimpleNamespace

import pytest
import torch

from espnet2.asr.ctc import CTC
from espnet2.asr.decoder.transducer_decoder import TransducerDecoder
from espnet2.asr.decoder.transformer_decoder import TransformerDecoder
from espnet2.asr.discrete_asr_espnet_model import ESPnetDiscreteASRModel
from espnet2.asr.encoder.conformer_encoder import ConformerEncoder
from espnet2.asr.encoder.transformer_encoder import TransformerEncoder
from espnet2.asr.espnet_model import ESPnetASRModel
from espnet2.asr_transducer.joint_network import JointNetwork
from espnet2.legacy.nets.e2e_asr_common import ErrorCalculator
from espnet2.legacy.nets.e2e_mt_common import ErrorCalculator as MTErrorCalculator
from espnet2.s2st.espnet_model import ESPnetS2STModel
from espnet2.s2t.espnet_ctc_model import ESPnetS2TCTCModel
from espnet2.s2t.espnet_model import ESPnetS2TModel
from espnet2.st.espnet_model import ESPnetSTModel


@pytest.mark.parametrize("encoder_arch", [TransformerEncoder, ConformerEncoder, None])
@pytest.mark.parametrize("decoder_arch", [TransformerDecoder, None])
@pytest.mark.parametrize("aux_ctc", [None, {"0": "lid"}])
def test_espnet_model(encoder_arch, decoder_arch, aux_ctc):
    vocab_size = 5
    if encoder_arch is not None:
        enc_out = 4
        encoder = encoder_arch(20, output_size=enc_out, linear_units=4, num_blocks=2)
    else:
        enc_out = 20
        encoder = None
    decoder = TransformerDecoder(vocab_size, enc_out, linear_units=4, num_blocks=2)
    ctc = CTC(odim=vocab_size, encoder_output_size=enc_out)

    model = ESPnetASRModel(
        vocab_size,
        token_list=["<blank>", "<unk>", "a", "i", "<eos>"],
        frontend=None,
        specaug=None,
        normalize=None,
        preencoder=None,
        encoder=encoder,
        postencoder=None,
        decoder=decoder,
        ctc=ctc,
        joint_network=None,
        aux_ctc=aux_ctc,
    )

    inputs = dict(
        speech=torch.randn(2, 10, 20, requires_grad=True),
        speech_lengths=torch.tensor([10, 8], dtype=torch.long),
        text=torch.randint(2, 4, [2, 4], dtype=torch.long),
        text_lengths=torch.tensor([4, 3], dtype=torch.long),
    )
    loss, *_ = model(**inputs)
    loss.backward()


@pytest.mark.parametrize("encoder_arch", [TransformerEncoder, ConformerEncoder])
@pytest.mark.parametrize("decoder_arch", [TransducerDecoder])
@pytest.mark.parametrize("multi_blank_durations", [[], [2]])
def test_espnet_model_transducer(encoder_arch, decoder_arch, multi_blank_durations):
    # Multi-Blank Transducer only supports GPU
    if len(multi_blank_durations) > 0 and not torch.cuda.is_available():
        pytest.skip("multi-blank transducer requires a GPU")
    device = "cuda" if len(multi_blank_durations) > 0 else "cpu"
    device = torch.device(device)

    vocab_size = 5
    enc_out = 4
    encoder = encoder_arch(20, output_size=enc_out, linear_units=4, num_blocks=2)
    decoder = TransducerDecoder(vocab_size, hidden_size=4)
    joint_network = JointNetwork(vocab_size, encoder_size=enc_out, decoder_size=4)
    ctc = CTC(odim=vocab_size, encoder_output_size=enc_out)

    model = ESPnetASRModel(
        vocab_size,
        token_list=["<blank>", "<unk>", "a", "i", "<eos>"],
        frontend=None,
        specaug=None,
        normalize=None,
        preencoder=None,
        encoder=encoder,
        postencoder=None,
        decoder=decoder,
        ctc=ctc,
        joint_network=joint_network,
        aux_ctc=None,
        transducer_multi_blank_durations=multi_blank_durations,
    ).to(device)

    inputs = dict(
        speech=torch.randn(2, 10, 20, requires_grad=True).to(device),
        speech_lengths=torch.tensor([10, 8], dtype=torch.long).to(device),
        text=torch.randint(2, 4, [2, 4], dtype=torch.long).to(device),
        text_lengths=torch.tensor([4, 3], dtype=torch.long).to(device),
    )
    loss, *_ = model(**inputs)
    loss.backward()


@pytest.mark.parametrize(
    "calc_ctc_loss, perfect_score",
    [
        (ESPnetASRModel._calc_ctc_loss, 0.0),
        (ESPnetDiscreteASRModel._calc_ctc_loss, 0.0),
        (ESPnetS2TModel._calc_ctc_loss, 0.0),
        (ESPnetS2TCTCModel._calc_ctc_loss, 0.0),
        (ESPnetSTModel._calc_asr_ctc_loss, 0.0),
        (ESPnetSTModel._calc_mt_ctc_loss, 1.0),  # BLEU
        (partial(ESPnetS2STModel._calc_ctc_loss, ctc_type="st"), 0.0),
    ],
)
def test_ctc_validation_score_ignores_padded_frames(calc_ctc_loss, perfect_score):
    token_list = ["<blank>", "<unk>", "a", "b", "c", "d", "<eos>"]
    vocab_size = len(token_list)
    ctc = CTC(odim=vocab_size, encoder_output_size=vocab_size)
    torch.nn.init.eye_(ctc.ctc_lo.weight)
    torch.nn.init.zeros_(ctc.ctc_lo.bias)
    cer = ErrorCalculator(token_list, "<space>", "<blank>")
    model = SimpleNamespace(
        training=False,
        na=1,
        ctc=ctc,
        st_ctc=ctc,
        error_calculator=cer,
        asr_error_calculator=cer,
        mt_error_calculator=MTErrorCalculator(token_list, "<space>", "<blank>"),
    )

    # Both utterances are "abcd". The second one has 4 frames, then padding for
    # which CTC predicts "ab": nothing trains the output there.
    frames = torch.tensor([[2, 3, 4, 5, 0, 0], [2, 3, 4, 5, 2, 3]])
    _, score = calc_ctc_loss(
        model,
        encoder_out=torch.nn.functional.one_hot(frames, vocab_size).float(),
        encoder_out_lens=torch.tensor([6, 4]),
        ys_pad=torch.tensor([[2, 3, 4, 5], [2, 3, 4, 5]]),
        ys_pad_lens=torch.tensor([4, 4]),
    )
    assert score == perfect_score
