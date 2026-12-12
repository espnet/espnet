import pytest
import torch

from espnet2.asr.frontend.asteroid_frontend import AsteroidFrontend
from espnet2.asr.frontend.default import DefaultFrontend
from espnet2.asr.frontend.melspec_torch import MelSpectrogramTorch
from espnet2.asr.specaug.specaug import SpecAug
from espnet2.layers.utterance_mvn import UtteranceMVN
from espnet2.spk.encoder.conformer_encoder import MfaConformerEncoder
from espnet2.spk.encoder.ecapa_tdnn_encoder import EcapaTdnnEncoder
from espnet2.spk.encoder.identity_encoder import IdentityEncoder
from espnet2.spk.encoder.rawnet3_encoder import RawNet3Encoder
from espnet2.spk.encoder.resnet_encoder import ResNetEncoder
from espnet2.spk.espnet_model import ESPnetSpeakerModel
from espnet2.spk.loss.aamsoftmax import AAMSoftmax
from espnet2.spk.loss.aamsoftmax_subcenter_intertopk import (
    ArcMarginProduct_intertopk_subcenter,
)
from espnet2.spk.pooling.chn_attn_stat_pooling import ChnAttnStatPooling
from espnet2.spk.pooling.mean_pooling import MeanPooling
from espnet2.spk.projector.rawnet3_projector import RawNet3Projector

frontend = AsteroidFrontend(sinc_filters=256, sinc_stride=16)

rawnet3_encoder = RawNet3Encoder(
    input_size=frontend.output_size(), ndim=16, output_size=24
)

frontend_melspec = MelSpectrogramTorch(n_mels=16)
ecapa_encoder = EcapaTdnnEncoder(
    frontend_melspec.output_size(), model_scale=2, ndim=16, output_size=24
)

chn_attn_stat_pooling = ChnAttnStatPooling(input_size=rawnet3_encoder.output_size())

rawnet3_projector = RawNet3Projector(
    input_size=chn_attn_stat_pooling.output_size(), output_size=8
)

aamsoftmax_loss = AAMSoftmax(
    nout=rawnet3_projector.output_size(),
    nclasses=10,
    margin=0.3,
    scale=15,
    easy_margin=False,
)
aamsoftmax_em_loss = AAMSoftmax(
    nout=rawnet3_projector.output_size(),
    nclasses=10,
    margin=0.3,
    scale=15,
    easy_margin=True,
)
aamsoftmax_topk_center_loss = ArcMarginProduct_intertopk_subcenter(
    nout=rawnet3_projector.output_size(),
    nclasses=10,
    margin=0.3,
    scale=15,
    K=2,
    mp=0.06,
    k_top=2,
)

specaug = SpecAug(
    apply_time_warp=True,
    time_warp_window=5,
    time_warp_mode="bicubic",
    apply_freq_mask=True,
    freq_mask_width_range=[0, 30],
    num_freq_mask=2,
    apply_time_mask=True,
    time_mask_width_range=[0, 40],
    num_time_mask=2,
)

normalize = UtteranceMVN()


@pytest.mark.parametrize(
    "frontend",
    [DefaultFrontend(n_fft=128, n_mels=16), AsteroidFrontend(sinc_filters=16)],
)
def test_embedding_keeps_frontend_precision_under_autocast(frontend):
    model = ESPnetSpeakerModel(
        frontend=frontend,
        specaug=None,
        normalize=UtteranceMVN(),
        encoder=IdentityEncoder(frontend.output_size()),
        pooling=MeanPooling(frontend.output_size()),
        projector=None,
        loss=None,
    ).eval()
    speech = torch.stack([torch.zeros(8000), torch.randn(8000) * 1e-6])
    with torch.no_grad():
        expected = model(speech, extract_embd=True)
        with torch.autocast("cpu", dtype=torch.float16):
            actual = model(speech, extract_embd=True)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("frontend", [frontend])
@pytest.mark.parametrize("encoder, projector", [(rawnet3_encoder, rawnet3_projector)])
@pytest.mark.parametrize("pooling", [chn_attn_stat_pooling])
@pytest.mark.parametrize("training", [True, False])
def test_single_channel_spk_model(frontend, encoder, pooling, projector, training):
    inputs = torch.randn(2, 8000)
    ilens = torch.LongTensor([8000, 7800])
    spk_labels = torch.randint(0, 10, (2,))
    spk_model = ESPnetSpeakerModel(
        frontend=frontend,
        specaug=None,
        normalize=None,
        encoder=encoder,
        pooling=pooling,
        projector=projector,
        loss=aamsoftmax_loss,
    )

    if training:
        spk_model.train()
    else:
        spk_model.eval()

    kwargs = {"speech": inputs, "speech_lengths": ilens, "spk_labels": spk_labels}
    loss, stats, weight = spk_model(**kwargs)

    if training:
        loss.backward()


@pytest.mark.parametrize("frontend", [frontend_melspec])
@pytest.mark.parametrize("encoder, projector", [(ecapa_encoder, rawnet3_projector)])
@pytest.mark.parametrize("pooling", [chn_attn_stat_pooling])
def test_melspec_spk_model(frontend, encoder, pooling, projector):
    inputs = torch.randn(2, 8000)
    ilens = torch.LongTensor([8000, 7800])
    spk_labels = torch.randint(0, 10, (2,))
    spk_model = ESPnetSpeakerModel(
        frontend=frontend,
        specaug=None,
        normalize=None,
        encoder=encoder,
        pooling=pooling,
        projector=projector,
        loss=aamsoftmax_loss,
    )

    spk_model.eval()

    kwargs = {"speech": inputs, "speech_lengths": ilens, "spk_labels": spk_labels}
    loss, stats, weight = spk_model(**kwargs)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize(
    "loss", [aamsoftmax_loss, aamsoftmax_em_loss, aamsoftmax_topk_center_loss]
)
def test_spk_loss(training, loss):
    inputs = torch.randn(2, 8000)
    ilens = torch.LongTensor([8000, 7800])
    spk_labels = torch.randint(0, 10, (2,))
    spk_model = ESPnetSpeakerModel(
        frontend=frontend,
        specaug=None,
        normalize=normalize,
        encoder=rawnet3_encoder,
        pooling=chn_attn_stat_pooling,
        projector=rawnet3_projector,
        loss=loss,
    )
    if training:
        spk_model.train()
    else:
        spk_model.eval()

    kwargs = {"speech": inputs, "speech_lengths": ilens, "spk_labels": spk_labels}

    if training:
        loss, stats, weight = spk_model(**kwargs)
    else:
        loss, stats, weight = spk_model(**kwargs)


class _RecordingMeanPooling(MeanPooling):
    def forward(self, x, feat_lengths=None):
        self.frames = x.size(-1)
        self.lengths = feat_lengths
        return super().forward(x, feat_lengths=feat_lengths)


def _subsampling_encoder(name, input_size):
    if name == "resnet":
        return ResNetEncoder(input_size, m_channels=4)
    return MfaConformerEncoder(
        input_size,
        output_size=8,
        attention_heads=2,
        linear_units=16,
        num_blocks=1,
        input_layer="conv2d2",
    )


@pytest.mark.parametrize("encoder_name", ["resnet", "mfaconformer"])
@pytest.mark.parametrize("ilens", [[8000, 5600], [8000, 8000]])
def test_pooling_gets_encoded_lengths(encoder_name, ilens):
    torch.manual_seed(0)
    # unlike MelSpectrogramTorch, DefaultFrontend returns per-utterance lengths
    frontend = DefaultFrontend(n_fft=128, hop_length=64, n_mels=16)
    encoder = _subsampling_encoder(encoder_name, frontend.output_size())
    pooling = _RecordingMeanPooling(input_size=encoder.output_size())
    spk_model = ESPnetSpeakerModel(
        frontend=frontend,
        specaug=None,
        normalize=None,
        encoder=encoder,
        pooling=pooling,
        projector=None,
        loss=None,
    ).eval()
    speech = torch.randn(2, 8000)
    speech_lengths = torch.tensor(ilens)

    with torch.no_grad():
        spk_model(speech, speech_lengths, extract_embd=True)
        expected = []
        for i, length in enumerate(ilens):
            feats, _ = spk_model.extract_feats(
                speech[i : i + 1, :length], speech_lengths[i : i + 1]
            )
            expected.append(encoder(feats).size(-1))

    assert pooling.lengths.tolist() == expected
    assert max(expected) == pooling.frames


def test_attentive_pooling_rejects_zero_encoded_frames():
    encoder = _subsampling_encoder("mfaconformer", input_size=16).eval()
    pooling = ChnAttnStatPooling(input_size=encoder.output_size()).eval()
    feats = torch.randn(2, 32, 16)
    feats[0, 4:] = 0

    with torch.inference_mode():
        frames, lengths = encoder(feats, torch.tensor([4, 32]))
        assert lengths.tolist() == [0, 13]
        with pytest.raises(ValueError, match="at least one valid frame per utterance"):
            pooling(frames, feat_lengths=lengths)


def test_pooling_gets_no_lengths_without_frontend():
    pooling = _RecordingMeanPooling(input_size=rawnet3_encoder.output_size())
    spk_model = ESPnetSpeakerModel(
        frontend=None,
        specaug=None,
        normalize=None,
        encoder=rawnet3_encoder,
        pooling=pooling,
        projector=None,
        loss=None,
    ).eval()
    with torch.no_grad():
        spk_model(torch.randn(2, 64, 256), extract_embd=True)
    assert pooling.lengths is None
