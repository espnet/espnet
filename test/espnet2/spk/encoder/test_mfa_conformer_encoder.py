import pytest
import torch

from espnet2.spk.encoder.conformer_encoder import MfaConformerEncoder


def _encoder(rel_pos_type, pos_enc_layer_type, selfattention_layer_type, **kwargs):
    torch.manual_seed(0)
    return MfaConformerEncoder(
        16,
        output_size=8,
        attention_heads=2,
        linear_units=16,
        num_blocks=2,
        rel_pos_type=rel_pos_type,
        pos_enc_layer_type=pos_enc_layer_type,
        selfattention_layer_type=selfattention_layer_type,
        cnn_module_kernel=3,
        **kwargs,
    )


@pytest.mark.parametrize(
    "rel_pos_type, pos_enc_layer_type, selfattention_layer_type",
    [
        ("legacy", "abs_pos", "selfattn"),
        ("latest", "rel_pos", "rel_selfattn"),
        ("legacy", "rel_pos", "rel_selfattn"),
    ],
)
def test_use_sdpa_reaches_every_attention(
    rel_pos_type, pos_enc_layer_type, selfattention_layer_type
):
    encoder = _encoder(
        rel_pos_type, pos_enc_layer_type, selfattention_layer_type, use_sdpa=True
    )
    attentions = [m for m in encoder.modules() if hasattr(m, "use_sdpa")]
    assert len(attentions) == 2 and all(m.use_sdpa for m in attentions)


@pytest.mark.parametrize("rel_pos_type", ["latest", "legacy"])
def test_use_sdpa_matches_the_default(rel_pos_type):
    x = torch.randn(2, 20, 16)

    # eval() so dropout does not make the two passes draw different masks.
    default_encoder = _encoder(rel_pos_type, "rel_pos", "rel_selfattn").eval()
    sdpa_encoder = _encoder(
        rel_pos_type, "rel_pos", "rel_selfattn", use_sdpa=True
    ).eval()
    with torch.no_grad():
        default_out = default_encoder(x)
        sdpa_out = sdpa_encoder(x)
    assert default_out.shape == sdpa_out.shape == (2, 16, 7)
    assert torch.allclose(default_out, sdpa_out, atol=1e-5)


def test_abs_pos_keeps_every_batch_item():
    x = torch.randn(2, 20, 16)
    encoder = _encoder("legacy", "abs_pos", "selfattn").eval()
    with torch.no_grad():
        out = encoder(x)
        single = encoder(x[1:])
    assert out.shape == (2, 16, 7)
    assert torch.allclose(out[1:], single, atol=1e-5)


@pytest.mark.parametrize("block_inputs", [None, "sequential", "shared"])
@pytest.mark.parametrize(
    "pos_enc_layer_type, selfattention_layer_type",
    [("abs_pos", "selfattn"), ("rel_pos", "rel_selfattn")],
)
def test_block_inputs(block_inputs, pos_enc_layer_type, selfattention_layer_type):
    kwargs = {} if block_inputs is None else {"block_inputs": block_inputs}
    encoder = _encoder(
        "latest", pos_enc_layer_type, selfattention_layer_type, **kwargs
    ).eval()
    embedded = []
    block_inputs_seen = []
    block_outputs = []

    def record_embedding(_module, _args, output):
        embedded.append(output[0])

    def record_block(_module, args, output):
        features, mask = args
        assert mask is None
        block_inputs_seen.append(features)
        block_outputs.append(output[0])

    encoder.embed.register_forward_hook(record_embedding)
    for block in encoder.encoders:
        block.register_forward_hook(record_block)

    with torch.no_grad():
        output = encoder(torch.randn(2, 20, 16))

    assert output.shape == (2, 16, 7)
    assert len(block_inputs_seen) == 2
    assert block_inputs_seen[0] is embedded[0]
    expected = embedded[0] if block_inputs == "shared" else block_outputs[0]
    assert block_inputs_seen[1] is expected


def test_invalid_block_inputs_raises():
    with pytest.raises(ValueError, match="block_inputs.*sequential.*shared"):
        _encoder("latest", "rel_pos", "rel_selfattn", block_inputs="invalid")
