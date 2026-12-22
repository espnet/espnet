import pytest
import torch

from espnet2.asr.encoder.vgg_rnn_encoder import VGGRNNEncoder


@pytest.mark.parametrize("rnn_type", ["lstm", "gru"])
@pytest.mark.parametrize("bidirectional", [True, False])
@pytest.mark.parametrize("use_projection", [True, False])
def test_Encoder_forward_backward(rnn_type, bidirectional, use_projection):
    encoder = VGGRNNEncoder(
        5, rnn_type=rnn_type, bidirectional=bidirectional, use_projection=use_projection
    )
    x = torch.randn(2, 10, 5, requires_grad=True)
    x_lens = torch.LongTensor([10, 8])
    y, _, _ = encoder(x, x_lens)
    y.sum().backward()


@pytest.mark.parametrize("use_projection", [True, False])
def test_Encoder_dropout_only_in_training(use_projection):
    encoder = VGGRNNEncoder(5, use_projection=use_projection, num_layers=2, dropout=0.5)
    x = torch.randn(2, 10, 5)
    x_lens = torch.LongTensor([10, 8])

    assert not torch.equal(encoder(x, x_lens)[0], encoder(x, x_lens)[0])
    encoder.eval()
    assert torch.equal(encoder(x, x_lens)[0], encoder(x, x_lens)[0])


def test_Encoder_output_size():
    encoder = VGGRNNEncoder(5, output_size=10)
    assert encoder.output_size() == 10


def test_Encoder_invalid_type():
    with pytest.raises(ValueError):
        VGGRNNEncoder(5, rnn_type="fff")
