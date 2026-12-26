import pytest
import torch

from espnet2.asr.decoder.transducer_decoder import TransducerDecoder
from espnet2.asr.transducer.beam_search_transducer import Hypothesis
from espnet2.asr.transducer.error_calculator import ErrorCalculatorTransducer
from espnet2.asr_transducer.joint_network import JointNetwork


@pytest.mark.parametrize(
    "report_opts",
    [
        {"report_cer": False, "report_wer": False},
        {"report_cer": True, "report_wer": True},
    ],
)
def test_transducer_error_calculator(report_opts):
    token_list = ["<blank>", "a", "b", "c", "<space>"]
    vocab_size = len(token_list)

    encoder_output_size = 4
    decoder_output_size = 4

    decoder = TransducerDecoder(
        vocab_size,
        hidden_size=decoder_output_size,
    )
    joint_net = JointNetwork(
        vocab_size, encoder_output_size, decoder_output_size, joint_space_size=2
    )

    error_calc = ErrorCalculatorTransducer(
        decoder,
        joint_net,
        token_list,
        "<space>",
        "<blank>",
        **report_opts,
    )

    enc_out = torch.randn(4, 30, encoder_output_size)
    target = torch.randint(0, vocab_size, [4, 20], dtype=torch.int32)

    with torch.no_grad():
        _, _ = error_calc(enc_out, target)


def test_transducer_error_calculator_ignores_padded_frames():
    token_list = ["<blank>", "a", "b", "c", "<space>"]
    vocab_size = len(token_list)
    error_calc = ErrorCalculatorTransducer(
        TransducerDecoder(vocab_size, hidden_size=4),
        JointNetwork(vocab_size, vocab_size, 4, joint_space_size=2),
        token_list,
        "<space>",
        "<blank>",
        report_cer=True,
        report_wer=True,
    )
    # One token per frame, so that every decoded padded frame adds a token.
    error_calc.beam_search = lambda enc_out: [
        Hypothesis(score=0.0, yseq=[0] + enc_out.argmax(-1).tolist(), dec_state=None)
    ]

    frames = torch.tensor([[1, 2, 3, 1], [1, 2, 3, 3]])
    enc_out = torch.nn.functional.one_hot(frames, vocab_size).float()
    target = torch.tensor([[1, 2, 3, 1], [1, 2, 0, 0]])

    assert error_calc(enc_out, target, torch.tensor([4, 2])) == (0.0, 0.0)
