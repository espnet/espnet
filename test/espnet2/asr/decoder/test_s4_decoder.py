import pytest
import torch

from espnet2.asr.decoder.s4_decoder import S4Decoder
from espnet2.legacy.nets.batch_beam_search import BatchBeamSearch

# Check to have torch.linalg


@pytest.mark.parametrize("input_layer", ["embed"])
@pytest.mark.parametrize("prenorm", [True, False])
@pytest.mark.parametrize("n_layers", [3, 6])
@pytest.mark.parametrize("residual", ["residual", None])
@pytest.mark.parametrize("norm", ["layer", "batch"])
@pytest.mark.parametrize("drop_path", [0.0, 0.1])
@pytest.mark.execution_timeout(10)
def test_S4Decoder_backward(input_layer, prenorm, n_layers, norm, residual, drop_path):
    # Skip test for the lower pytorch versions
    layer = [
        {"_name_": "s4", "keops": True},  # Do not use custom Cauchy kernel (CUDA)
        {"_name_": "mha", "n_head": 4},
        {"_name_": "ff"},
    ]
    decoder = S4Decoder(
        vocab_size=10,
        encoder_output_size=12,
        input_layer=input_layer,
        prenorm=prenorm,
        n_layers=n_layers,
        layer=layer,
        norm=norm,
        residual=residual,
        drop_path=drop_path,
    )
    x = torch.randn(2, 9, 12)
    x_lens = torch.tensor([9, 7], dtype=torch.long)
    t = torch.randint(0, 10, [2, 4], dtype=torch.long)
    t_lens = torch.tensor([4, 3], dtype=torch.long)
    z_all, ys_in_lens = decoder(x, x_lens, t, t_lens)
    z_all.sum().backward()


@pytest.mark.parametrize("input_layer", ["embed"])
@pytest.mark.parametrize("prenorm", [True, False])
@pytest.mark.parametrize("n_layers", [3, 6])
@pytest.mark.parametrize("residual", ["residual", None])
@pytest.mark.parametrize("norm", ["layer", "batch"])
@pytest.mark.parametrize("drop_path", [0.0, 0.1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.execution_timeout(10)
def test_S4Decoder_batch_beam_search(
    input_layer, prenorm, n_layers, norm, residual, drop_path, dtype
):
    # Skip test for the lower pytorch versions
    token_list = ["<blank>", "a", "b", "c", "unk", "<eos>"]
    vocab_size = len(token_list)
    encoder_output_size = 4
    layer = [
        {"_name_": "s4", "keops": True},  # Do not use custom Cauchy kernel
        {"_name_": "mha", "n_head": 4},
        {"_name_": "ff"},
    ]

    decoder = S4Decoder(
        vocab_size=vocab_size,
        encoder_output_size=encoder_output_size,
        input_layer=input_layer,
        prenorm=prenorm,
        n_layers=n_layers,
        layer=layer,
        norm=norm,
        residual=residual,
        drop_path=drop_path,
    )
    beam = BatchBeamSearch(
        beam_size=3,
        vocab_size=vocab_size,
        weights={"test": 1.0},
        scorers={"test": decoder},
        token_list=token_list,
        sos=vocab_size - 1,
        eos=vocab_size - 1,
        pre_beam_score_key=None,
    )
    beam.to(dtype=dtype).eval()

    for module in beam.nn_dict.test.modules():
        if hasattr(module, "setup_step"):
            module.setup_step()

    enc = torch.randn(10, encoder_output_size).type(dtype)
    with torch.no_grad():
        beam(
            x=enc,
            maxlenratio=0.0,
            minlenratio=0.0,
        )


@pytest.mark.execution_timeout(10)
def test_S4Decoder_batch_score_keeps_each_state():
    layer = [
        {"_name_": "s4", "keops": True},  # Do not use custom Cauchy kernel
        {"_name_": "mha", "n_head": 4},
        {"_name_": "ff"},
    ]
    decoder = S4Decoder(
        vocab_size=10,
        encoder_output_size=12,
        n_layers=2,
        layer=layer,
        norm="layer",
        residual="residual",
    ).eval()
    for module in decoder.modules():
        if hasattr(module, "setup_step"):
            module.setup_step()

    xs = torch.randn(3, 9, 12)
    ys = torch.tensor([[9, 1, 2, 3], [9, 4, 5, 6], [9, 7, 8, 1]])
    states = [decoder.init_state(x) for x in xs]
    alone = [[decoder.init_state(x)] for x in xs]
    with torch.no_grad():
        for i in range(1, ys.size(1) + 1):
            logp, states = decoder.batch_score(ys[:, :i], states, xs)
            for b in range(len(ys)):
                expected, alone[b] = decoder.batch_score(
                    ys[b : b + 1, :i], alone[b], xs[b : b + 1]
                )
                torch.testing.assert_close(logp[b], expected[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("ylen", [7, 8])
@pytest.mark.execution_timeout(10)
def test_S4Decoder_forward_matches_batch_score(ylen):
    """The convolution in forward and the recurrence in step are the same model."""
    torch.manual_seed(0)
    vocab_size = 6
    encoder_output_size = 4
    decoder = S4Decoder(
        vocab_size=vocab_size,
        encoder_output_size=encoder_output_size,
        n_layers=2,
        layer=[
            {"_name_": "s4", "keops": True},  # Do not use custom Cauchy kernel
            {"_name_": "mha", "n_head": 2},
            {"_name_": "ff"},
        ],
        norm="layer",
        residual="residual",
    )
    decoder.to(dtype=torch.float64).eval()
    for module in decoder.modules():
        if hasattr(module, "setup_step"):
            module.setup_step()

    enc = torch.randn(1, 10, encoder_output_size, dtype=torch.float64)
    ys = torch.randint(0, vocab_size, (1, ylen))
    with torch.no_grad():
        logits, _ = decoder(enc, torch.tensor([10]), ys, torch.tensor([ylen]))
        states = [decoder.init_state(enc)]
        stepwise = []
        for i in range(1, ylen + 1):
            logp, states = decoder.batch_score(ys[:, :i], states, enc)
            stepwise.append(logp)

    torch.testing.assert_close(
        torch.stack(stepwise, dim=1), logits.log_softmax(dim=-1), rtol=0, atol=1e-9
    )
