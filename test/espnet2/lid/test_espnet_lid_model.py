import pytest
import torch
import torch.nn as nn

from espnet2.asr.frontend.default import DefaultFrontend
from espnet2.asr.specaug.specaug import SpecAug
from espnet2.layers.utterance_mvn import UtteranceMVN
from espnet2.lid.espnet_model import ESPnetLIDModel
from espnet2.spk.encoder.ecapa_tdnn_encoder import EcapaTdnnEncoder
from espnet2.spk.encoder.xvector_encoder import XvectorEncoder
from espnet2.spk.loss.aamsoftmax_subcenter_intertopk import (
    ArcMarginProduct_intertopk_subcenter,
)
from espnet2.spk.pooling.chn_attn_stat_pooling import ChnAttnStatPooling
from espnet2.spk.pooling.mean_pooling import MeanPooling
from espnet2.spk.projector.rawnet3_projector import RawNet3Projector

default_frontend = DefaultFrontend(
    fs=16000,
    n_mels=80,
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

ecapa_tdnn_encoder = EcapaTdnnEncoder(
    default_frontend.output_size(), model_scale=2, ndim=16, output_size=24
)

chan_attn_stat_pooling = ChnAttnStatPooling(input_size=ecapa_tdnn_encoder.output_size())

rawnet3_projector = RawNet3Projector(
    input_size=chan_attn_stat_pooling.output_size(), output_size=8
)

aamsoftmax_it_sub_loss = ArcMarginProduct_intertopk_subcenter(
    nout=rawnet3_projector.output_size(),
    nclasses=10,
    margin=0.3,
    scale=15,
    K=2,
    mp=0.06,
    k_top=2,
)


@pytest.mark.parametrize("frontend", [default_frontend])
@pytest.mark.parametrize("specaug", [specaug])
@pytest.mark.parametrize("normalize", [normalize])
@pytest.mark.parametrize("encoder", [ecapa_tdnn_encoder])
@pytest.mark.parametrize("pooling", [chan_attn_stat_pooling])
@pytest.mark.parametrize("projector", [rawnet3_projector])
@pytest.mark.parametrize("loss", [aamsoftmax_it_sub_loss])
@pytest.mark.parametrize("training", [True, False])
def test_lid_model(
    frontend, specaug, normalize, encoder, pooling, projector, loss, training
):
    inputs = torch.randn(2, 8000)
    ilens = torch.LongTensor([8000, 7800])
    lid_labels = torch.randint(0, 10, (2,))
    lid_model = ESPnetLIDModel(
        frontend=frontend,
        specaug=specaug,
        normalize=normalize,
        encoder=encoder,
        pooling=pooling,
        projector=projector,
        loss=loss,
    )

    if training:
        lid_model.train()
    else:
        lid_model.eval()

    kwargs = {"speech": inputs, "speech_lengths": ilens, "lid_labels": lid_labels}

    if training:
        loss, *_ = lid_model(**kwargs)
        loss.backward()
    else:
        loss, *_ = lid_model(**kwargs)


@pytest.fixture(params=[None, "default"])
def plain_lid_args(request):
    from espnet2.tasks.lid import LIDTask

    args = LIDTask.get_parser().parse_args([])
    args.model_conf = {}
    args.frontend = request.param
    args.frontend_conf = dict(n_fft=64, hop_length=16, n_mels=8)
    args.input_size = 8
    args.encoder = "identity"
    args.pooling = "mean"
    args.projector = "rawnet3"
    args.projector_conf = dict(output_size=4)
    args.loss = "softmax"
    args.lang_num = 4
    return args


def test_default_lid_checkpoint_and_forward_contract(plain_lid_args):
    from espnet2.tasks.lid import LIDTask

    model = LIDTask.build_model(plain_lid_args).eval()
    # Existing LID checkpoints contain only the classification architecture.
    expected_keys = {
        "projector.bn.weight",
        "projector.bn.bias",
        "projector.bn.running_mean",
        "projector.bn.running_var",
        "projector.bn.num_batches_tracked",
        "projector.fc.weight",
        "projector.fc.bias",
        "loss.weight",
    }
    if model.frontend is not None:
        expected_keys.add("frontend.logmel.melmat")
    assert set(model.state_dict()) == expected_keys
    assert model.lang2vec_head is None
    assert model.conditioned_layers == []
    lengths = torch.tensor([320, 280])
    speech = (
        torch.randn(2, 320) if model.frontend is not None else torch.randn(2, 320, 8)
    )
    labels = torch.tensor([0, 1])
    feats, feat_lengths = model.extract_feats(speech, lengths)
    assert model.collect_feats(speech, lengths)["feats"].shape == feats.shape
    expected_embeddings = model.projector(
        model.pooling(feats.transpose(1, 2), feat_lengths=feat_lengths)
    )
    expected_logits = torch.nn.functional.linear(
        torch.nn.functional.normalize(expected_embeddings),
        torch.nn.functional.normalize(model.loss.weight),
    )
    expected_loss = torch.nn.functional.cross_entropy(expected_logits, labels)
    # Extra data fields must not activate auxiliary training on ordinary LID.
    loss, stats, weight = model(
        speech, lengths, labels, lang2vecs=torch.full((2, 3), float("nan"))
    )
    torch.testing.assert_close(loss, expected_loss.reshape_as(loss))
    assert set(stats) == {"loss", "accuracy"}
    assert weight == 2
    # Retain the original fourth positional argument for embedding extraction.
    embeddings, predictions = model(speech, lengths, None, True)
    torch.testing.assert_close(embeddings, expected_embeddings)
    torch.testing.assert_close(predictions, expected_logits.argmax(dim=-1))
    loss.backward()
    assert model.loss.weight.grad is not None
    assert model.projector.fc.weight.grad is not None


def test_downstream_auxiliary_with_non_ssl_frontend(plain_lid_args):
    from espnet2.tasks.lid import LIDTask

    plain_lid_args.model_conf = dict(lang2vec_dim=3, lang2vec_weight=0.2)
    model = LIDTask.build_model(plain_lid_args)
    assert model.conditioned_layers == []
    speech = (
        torch.randn(2, 320) if model.frontend is not None else torch.randn(2, 320, 8)
    )
    loss, stats, _ = model(
        speech,
        torch.tensor([320, 280]),
        lid_labels=torch.tensor([0, 1]),
        lang2vecs=torch.randn(2, 3),
    )
    torch.testing.assert_close(
        loss.detach(),
        0.8 * stats["class_loss"] + 0.2 * stats["lang2vec_loss_downstream"],
    )
    loss.backward()
    assert model.lang2vec_head.weight.grad.abs().sum() > 0
    assert model.loss.weight.grad.abs().sum() > 0


def test_conditioning_requires_ssl_frontend(plain_lid_args):
    from espnet2.tasks.lid import LIDTask

    plain_lid_args.model_conf = dict(lang2vec_conditioning_layers=[0])
    plain_lid_args.encoder_condition = "identity"
    plain_lid_args.pooling_condition = "mean"
    plain_lid_args.projector_condition = "rawnet3"
    with pytest.raises(ValueError, match="require S3prlFrontend"):
        LIDTask.build_model(plain_lid_args)


class _RecordingMeanPooling(MeanPooling):
    def forward(self, x, feat_lengths=None):
        self.frames = x.size(-1)
        self.lengths = feat_lengths
        return super().forward(x, feat_lengths=feat_lengths)


def test_lid_pooling_gets_encoded_lengths():
    torch.manual_seed(0)
    frontend = DefaultFrontend(n_fft=128, hop_length=64, n_mels=16)
    encoder = XvectorEncoder(frontend.output_size(), ndim=8, output_size=12)
    pooling = _RecordingMeanPooling(input_size=encoder.output_size())
    projector = RawNet3Projector(input_size=pooling.output_size(), output_size=8)
    lid_model = ESPnetLIDModel(
        frontend=frontend,
        specaug=None,
        normalize=None,
        encoder=encoder,
        pooling=pooling,
        projector=projector,
        loss=ArcMarginProduct_intertopk_subcenter(
            nout=8, nclasses=10, margin=0.3, scale=15, K=2, mp=0.06, k_top=2
        ),
    ).eval()
    speech = torch.randn(2, 8000)
    speech_lengths = torch.tensor([8000, 5600])

    with torch.no_grad():
        lid_model(speech, speech_lengths, extract_embd=True)
        expected = []
        for i, length in enumerate(speech_lengths.tolist()):
            feats, _ = lid_model.extract_feats(
                speech[i : i + 1, :length], speech_lengths[i : i + 1]
            )
            expected.append(encoder(feats).size(-1))

    assert pooling.lengths.tolist() == expected
    assert max(expected) == pooling.frames


def test_conditioned_layer_pools_over_encoded_lengths():
    from espnet2.lid.conditioned_layer import Lang2VecConditionedLayer

    torch.manual_seed(0)
    encoder = XvectorEncoder(16, ndim=8, output_size=12)
    pooling = _RecordingMeanPooling(input_size=encoder.output_size())
    layer = Lang2VecConditionedLayer(
        layer=lambda hidden_states, **kwargs: (hidden_states,),
        encoder=encoder,
        pooling=pooling,
        projector=nn.Identity(),
        prediction=nn.Linear(12, 4),
    ).eval()
    hidden_states = torch.randn(2, 40, 16)
    attention_mask = torch.arange(40)[None, :] < torch.tensor([[40], [25]])

    with torch.no_grad():
        layer(hidden_states, attention_mask=attention_mask)
        expected = [
            encoder(hidden_states[i : i + 1, :n]).size(-1)
            for i, n in [(0, 40), (1, 25)]
        ]

    assert pooling.lengths.tolist() == expected
    assert pooling.frames == expected[0]
