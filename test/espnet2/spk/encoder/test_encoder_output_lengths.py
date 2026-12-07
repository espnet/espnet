import pytest
import torch

from espnet2.spk.encoder.conformer_encoder import MfaConformerEncoder
from espnet2.spk.encoder.e_branchformer_encoder import EBranchformerSpkEncoder
from espnet2.spk.encoder.ecapa_tdnn_encoder import EcapaTdnnEncoder
from espnet2.spk.encoder.identity_encoder import IdentityEncoder
from espnet2.spk.encoder.rawnet3_encoder import RawNet3Encoder
from espnet2.spk.encoder.resnet_encoder import ResNetEncoder
from espnet2.spk.encoder.ska_tdnn_encoder import SkaTdnnEncoder
from espnet2.spk.encoder.xvector_encoder import XvectorEncoder

IDIM = 16

ENCODERS = {
    "mfaconformer": lambda: MfaConformerEncoder(
        IDIM,
        output_size=8,
        attention_heads=2,
        linear_units=16,
        num_blocks=1,
        input_layer="conv2d2",
    ),
    "e_branchformer": lambda: EBranchformerSpkEncoder(
        IDIM,
        output_size=8,
        attention_heads=2,
        linear_units=16,
        cgmlp_linear_units=16,
        num_blocks=1,
        input_layer="conv2d2",
    ),
    "mfaconformer_conv2d8": lambda: MfaConformerEncoder(
        IDIM,
        output_size=8,
        attention_heads=2,
        linear_units=16,
        num_blocks=1,
        input_layer="conv2d8",
    ),
    "e_branchformer_linear": lambda: EBranchformerSpkEncoder(
        IDIM,
        output_size=8,
        attention_heads=2,
        linear_units=16,
        cgmlp_linear_units=16,
        num_blocks=1,
        input_layer="linear",
    ),
    "resnet": lambda: ResNetEncoder(IDIM, m_channels=4),
    "resnet_bottleneck": lambda: ResNetEncoder(
        IDIM, m_channels=4, resnet_type="resnet50"
    ),
    "rawnet3": lambda: RawNet3Encoder(IDIM, ndim=16, output_size=24, model_scale=2),
    "ska_tdnn": lambda: SkaTdnnEncoder(
        IDIM, ndim=16, ska_dim=4, output_size=24, model_scale=2
    ),
    "xvector": lambda: XvectorEncoder(IDIM, ndim=8, output_size=12),
    "ecapa_tdnn": lambda: EcapaTdnnEncoder(
        IDIM, model_scale=2, ndim=16, output_size=24
    ),
    "identity": lambda: IdentityEncoder(IDIM),
}


@pytest.mark.parametrize("dtype", [torch.long, torch.float32])
@pytest.mark.parametrize("name", list(ENCODERS))
def test_output_lengths_match_unpadded_encoding(name, dtype):
    torch.manual_seed(0)
    encoder = ENCODERS[name]().eval()
    # MelSpectrogramTorch gives float lengths, most frontends give long ones
    x_lengths = torch.tensor([121, 100, 77], dtype=dtype)
    x = torch.randn(len(x_lengths), int(x_lengths.max()), IDIM)

    with torch.no_grad():
        out, out_lengths = encoder(x, x_lengths)
        assert out.shape[0] == len(x_lengths)
        assert int(out_lengths.max()) == out.size(-1)
        for i, length in enumerate(x_lengths.long().tolist()):
            # each utterance encoded alone gives its true number of frames
            alone = encoder(x[i : i + 1, :length])
            assert int(out_lengths[i]) == alone.size(-1)


@pytest.mark.parametrize("name", list(ENCODERS))
def test_without_lengths_returns_only_features(name):
    encoder = ENCODERS[name]().eval()
    x = torch.randn(2, 64, IDIM)
    with torch.no_grad():
        out = encoder(x)
        out_with_lengths, _ = encoder(x, torch.tensor([64, 64]))
    assert isinstance(out, torch.Tensor)
    torch.testing.assert_close(out, out_with_lengths)
