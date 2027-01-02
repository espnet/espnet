import pytest
import torch

from espnet2.enh.decoder.conv_decoder import ConvDecoder
from espnet2.enh.decoder.null_decoder import NullDecoder
from espnet2.enh.decoder.stft_decoder import STFTDecoder
from espnet2.enh.encoder.conv_encoder import ConvEncoder
from espnet2.enh.encoder.null_encoder import NullEncoder
from espnet2.enh.encoder.stft_encoder import STFTEncoder
from espnet2.enh.espnet_model import ESPnetEnhancementModel
from espnet2.enh.loss.criterions.tf_domain import (
    FrequencyDomainDPCL,
    FrequencyDomainL1,
    FrequencyDomainMSE,
)
from espnet2.enh.loss.criterions.time_domain import MultiResL1SpecLoss, SISNRLoss
from espnet2.enh.loss.wrappers.dpcl_solver import DPCLSolver
from espnet2.enh.loss.wrappers.fixed_order import FixedOrderSolver
from espnet2.enh.loss.wrappers.multilayer_pit_solver import MultiLayerPITSolver
from espnet2.enh.loss.wrappers.pit_solver import PITSolver
from espnet2.enh.separator.abs_separator import AbsSeparator
from espnet2.enh.separator.conformer_separator import ConformerSeparator
from espnet2.enh.separator.dc_crn_separator import DC_CRNSeparator
from espnet2.enh.separator.dccrn_separator import DCCRNSeparator
from espnet2.enh.separator.dpcl_e2e_separator import DPCLE2ESeparator
from espnet2.enh.separator.dpcl_separator import DPCLSeparator
from espnet2.enh.separator.dprnn_separator import DPRNNSeparator
from espnet2.enh.separator.dptnet_separator import DPTNetSeparator
from espnet2.enh.separator.ineube_separator import iNeuBe
from espnet2.enh.separator.neural_beamformer import NeuralBeamformer
from espnet2.enh.separator.rnn_separator import RNNSeparator
from espnet2.enh.separator.svoice_separator import SVoiceSeparator
from espnet2.enh.separator.tcn_separator import TCNSeparator
from espnet2.enh.separator.tfgridnet_separator import TFGridNet
from espnet2.enh.separator.tfgridnetv2_separator import TFGridNetV2
from espnet2.enh.separator.tfgridnetv3_separator import TFGridNetV3
from espnet2.enh.separator.transformer_separator import TransformerSeparator
from espnet2.enh.separator.uses_separator import USESSeparator

stft_encoder = STFTEncoder(n_fft=32, hop_length=16)

stft_encoder_bultin_complex = STFTEncoder(
    n_fft=32, hop_length=16, use_builtin_complex=True
)

stft_decoder = STFTDecoder(n_fft=32, hop_length=16)

conv_encoder = ConvEncoder(channel=17, kernel_size=36, stride=18)

conv_decoder = ConvDecoder(channel=17, kernel_size=36, stride=18)

null_encoder = NullEncoder()

null_decoder = NullDecoder()

conformer_separator = ConformerSeparator(
    input_dim=17, predict_noise=True, adim=8, aheads=2, layers=2, linear_units=10
)

dc_crn_separator = DC_CRNSeparator(
    input_dim=17, predict_noise=True, input_channels=[2, 2, 4]
)

dccrn_separator = DCCRNSeparator(
    input_dim=17, num_spk=1, kernel_num=[32, 64, 128], use_noise_mask=True
)

dprnn_separator = DPRNNSeparator(
    input_dim=17, predict_noise=True, layer=1, unit=10, segment_size=4
)

dptnet_separator = DPTNetSeparator(
    input_dim=16, predict_noise=True, layer=1, unit=10, segment_size=4
)

rnn_separator = RNNSeparator(input_dim=17, predict_noise=True, layer=1, unit=10)

svoice_separator = SVoiceSeparator(
    input_dim=17,
    enc_dim=4,
    kernel_size=4,
    hidden_size=4,
    num_spk=2,
    num_layers=2,
    segment_size=4,
    bidirectional=False,
    input_normalize=False,
)

tcn_separator = TCNSeparator(
    input_dim=17,
    predict_noise=True,
    layer=2,
    stack=1,
    bottleneck_dim=10,
    hidden_dim=10,
    kernel=3,
)

transformer_separator = TransformerSeparator(
    input_dim=17, predict_noise=True, adim=8, aheads=2, layers=2, linear_units=10
)

si_snr_loss = SISNRLoss()
tf_mse_loss = FrequencyDomainMSE()
tf_l1_loss = FrequencyDomainL1()

pit_wrapper = PITSolver(criterion=si_snr_loss)
multilayer_pit_solver = MultiLayerPITSolver(criterion=si_snr_loss)
fix_order_solver = FixedOrderSolver(criterion=tf_mse_loss)


@pytest.mark.parametrize("training", [True, False])
def test_criterion_behavior_validation(training):
    inputs = torch.randn(2, 300)
    ilens = torch.LongTensor([300, 200])
    speech_refs = [torch.randn(2, 300).float(), torch.randn(2, 300).float()]
    enh_model = ESPnetEnhancementModel(
        encoder=stft_encoder,
        separator=rnn_separator,
        decoder=stft_decoder,
        mask_module=None,
        loss_wrappers=[PITSolver(criterion=SISNRLoss(only_for_test=True))],
    )

    if training:
        enh_model.train()
    else:
        enh_model.eval()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(2)},
    }

    if training:
        with pytest.raises(AttributeError):
            loss, stats, weight = enh_model(**kwargs)
    else:
        loss, stats, weight = enh_model(**kwargs)


@pytest.mark.parametrize(
    "encoder, decoder",
    [
        (stft_encoder, stft_decoder),
        (stft_encoder_bultin_complex, stft_decoder),
        (conv_encoder, conv_decoder),
    ],
)
@pytest.mark.parametrize(
    "separator",
    [
        conformer_separator,
        dc_crn_separator,
        dccrn_separator,
        dprnn_separator,
        rnn_separator,
        tcn_separator,
        transformer_separator,
    ],
)
def test_criterion_behavior_noise(encoder, decoder, separator):
    if not isinstance(encoder, STFTEncoder) and isinstance(
        separator, (DCCRNSeparator, DC_CRNSeparator)
    ):
        # skip because DCCRNSeparator and DC_CRNSeparator only work
        # for complex spectrum features
        return
    inputs = torch.randn(2, 300)
    ilens = torch.LongTensor([300, 200])
    speech_refs = [torch.randn(2, 300).float(), torch.randn(2, 300).float()]
    noise_ref = torch.randn(2, 300)
    enh_model = ESPnetEnhancementModel(
        encoder=encoder,
        separator=separator,
        decoder=decoder,
        mask_module=None,
        loss_wrappers=[PITSolver(criterion=SISNRLoss(is_noise_loss=True))],
    )

    enh_model.train()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(2)},
        "noise_ref1": noise_ref,
    }
    loss, stats, weight = enh_model(**kwargs)


@pytest.mark.parametrize("loss_type", ["mask_mse", "spectrum"])
@pytest.mark.parametrize("num_spk", [1, 2])
def test_criterion_behavior_dereverb(loss_type, num_spk):
    inputs = torch.randn(2, 300)
    ilens = torch.LongTensor([300, 200])
    speech_refs = [torch.randn(2, 300).float() for _ in range(num_spk)]
    dereverb_ref = [torch.randn(2, 300).float() for _ in range(num_spk)]
    beamformer = NeuralBeamformer(
        input_dim=17,
        loss_type=loss_type,
        num_spk=num_spk,
        use_wpe=True,
        wlayers=2,
        wunits=2,
        wprojs=2,
        use_dnn_mask_for_wpe=True,
        multi_source_wpe=True,
        use_beamformer=True,
        blayers=2,
        bunits=2,
        bprojs=2,
        badim=2,
        ref_channel=0,
        use_noise_mask=False,
    )
    if loss_type == "mask_mse":
        loss_wrapper = PITSolver(
            criterion=FrequencyDomainMSE(
                compute_on_mask=True, mask_type="PSM", is_dereverb_loss=True
            )
        )
    else:
        loss_wrapper = PITSolver(criterion=SISNRLoss(is_dereverb_loss=True))
    enh_model = ESPnetEnhancementModel(
        encoder=stft_encoder,
        separator=beamformer,
        decoder=stft_decoder,
        mask_module=None,
        loss_wrappers=[loss_wrapper],
    )

    enh_model.train()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(num_spk)},
        "dereverb_ref1": dereverb_ref[0],
    }
    loss, stats, weight = enh_model(**kwargs)


@pytest.mark.parametrize("training", [True, False])
def test_noise_mask_loss_beamformer(training):
    # In the training stage, the beamformer predicts "mask_noise1" but not "noise1"
    beamformer = NeuralBeamformer(
        input_dim=17,
        loss_type="mask_mse",
        num_spk=1,
        use_wpe=False,
        use_beamformer=True,
        blayers=1,
        bunits=2,
        bprojs=2,
        badim=2,
        ref_channel=0,
        use_noise_mask=True,
    )
    criterions = [
        FrequencyDomainMSE(compute_on_mask=True, mask_type="PSM"),
        FrequencyDomainMSE(compute_on_mask=True, mask_type="PSM", is_noise_loss=True),
    ]
    enh_model = ESPnetEnhancementModel(
        encoder=stft_encoder,
        separator=beamformer,
        decoder=stft_decoder,
        mask_module=None,
        loss_wrappers=[FixedOrderSolver(criterion=c) for c in criterions],
    )
    enh_model.train(training)

    loss, stats, _ = enh_model(
        speech_mix=torch.randn(2, 300, 2),
        speech_mix_lengths=torch.LongTensor([300, 200]),
        speech_ref1=torch.randn(2, 300, 2),
        noise_ref1=torch.randn(2, 300, 2),
    )
    assert torch.isfinite(stats[criterions[1].name])
    assert torch.isclose(loss, sum(stats[c.name] for c in criterions))
    if training:
        loss.backward()


class _IdentitySeparator(AbsSeparator):
    """Return the input as the speech, noise and dereverberated speech."""

    def __init__(self, single_channel_output):
        super().__init__()
        self.ref_channel = 1
        self.single_channel_output = single_channel_output

    def forward(self, input, ilens, additional=None):
        if input.dim() == 4 and self.single_channel_output:
            input = input[:, :, self.ref_channel]
        return [input], ilens, {"noise1": input, "dereverb1": input}

    @property
    def num_spk(self):
        return 1


@pytest.mark.parametrize("option", ["normalize_variance", "normalize_variance_per_ch"])
@pytest.mark.parametrize(
    "num_ch, single_channel_output", [(1, True), (2, True), (2, False)]
)
def test_normalize_variance_scale(option, num_ch, single_channel_output):
    # All outputs equal the input mixture, so every loss is zero
    # if and only if the outputs have the same scale as the references
    criterions = [
        FrequencyDomainMSE(),
        FrequencyDomainMSE(is_noise_loss=True),
        FrequencyDomainMSE(is_dereverb_loss=True),
    ]
    enh_model = ESPnetEnhancementModel(
        encoder=stft_encoder,
        separator=_IdentitySeparator(single_channel_output),
        decoder=stft_decoder,
        mask_module=None,
        loss_wrappers=[FixedOrderSolver(criterion=c) for c in criterions],
        **{option: True},
    )
    enh_model.eval()

    mix = torch.randn(2, 320, num_ch) * torch.tensor([5.0, 10.0])[:num_ch]
    mix = mix.squeeze(-1)
    _, stats, _ = enh_model(
        speech_mix=mix,
        speech_mix_lengths=torch.LongTensor([320, 320]),
        speech_ref1=mix,
        noise_ref1=mix,
        dereverb_ref1=mix,
    )
    for c in criterions:
        assert stats[c.name] < 1e-6, (c.name, stats[c.name])


@pytest.mark.parametrize("category, category_weight", [(0, 1.0), (1, 0.5), (2, 2.0)])
def test_category_weights(category, category_weight):
    criterions = [SISNRLoss(), FrequencyDomainL1(), FrequencyDomainMSE()]
    enh_model = ESPnetEnhancementModel(
        encoder=stft_encoder,
        separator=RNNSeparator(input_dim=17, layer=1, unit=10, num_spk=1),
        decoder=stft_decoder,
        mask_module=None,
        loss_wrappers=[FixedOrderSolver(criterion=c, weight=0.1) for c in criterions],
        categories=["a", "b", "c"],
        category_weights=[1.0, 0.5, 2.0],
    )
    enh_model.train()

    loss, stats, _ = enh_model(
        speech_mix=torch.randn(2, 300),
        speech_mix_lengths=torch.LongTensor([300, 200]),
        speech_ref1=torch.randn(2, 300),
        utt2category=torch.tensor([category, category]),
    )
    name = ["a", "b", "c"][category]
    unweighted = sum(0.1 * stats[f"{c.name}_{name}"] for c in criterions)
    assert torch.isclose(loss, category_weight * unweighted)


@pytest.mark.parametrize(
    "criterion_class, criterion_conf",
    [
        (SISNRLoss, {}),
        (MultiResL1SpecLoss, {}),
        (FrequencyDomainMSE, {}),
        (FrequencyDomainMSE, {"compute_on_mask": True, "mask_type": "PSM"}),
        (FrequencyDomainL1, {}),
    ],
)
@pytest.mark.parametrize("num_spk", [1, 2])
def test_speech_and_dereverb_losses(criterion_class, criterion_conf, num_spk):
    # The separator predicts one dereverberated signal for each speaker, and only
    # for the categories whose name ends with "_both"
    separator = USESSeparator(
        input_dim=17,
        num_spk=num_spk,
        enc_channels=8,
        bottleneck_size=4,
        num_blocks=2,
        num_spatial_blocks=1,
        segment_size=8,
        memory_size=2,
        memory_types=2,
        hidden_size=4,
        att_heads=1,
        ch_att_dim=4,
    )
    criterions = [
        criterion_class(**criterion_conf),
        criterion_class(**criterion_conf, is_dereverb_loss=True),
    ]
    enh_model = ESPnetEnhancementModel(
        encoder=stft_encoder_bultin_complex,
        separator=separator,
        decoder=stft_decoder,
        mask_module=None,
        loss_wrappers=[FixedOrderSolver(criterion=c) for c in criterions],
        categories=["1ch", "1ch_both"],
    )
    enh_model.train()
    kwargs = {
        "speech_mix": torch.randn(2, 300),
        "speech_mix_lengths": torch.LongTensor([300, 200]),
        **{f"speech_ref{i + 1}": torch.randn(2, 300) for i in range(num_spk)},
        **{f"dereverb_ref{i + 1}": torch.randn(2, 300) for i in range(num_spk)},
    }
    speech_loss, dereverb_loss = [c.name for c in criterions]

    loss, stats, _ = enh_model(**kwargs, utt2category=torch.tensor([0, 0]))
    assert torch.isclose(loss, stats[f"{speech_loss}_1ch"])
    assert torch.isnan(stats[f"{dereverb_loss}_1ch"])

    loss, stats, _ = enh_model(**kwargs, utt2category=torch.tensor([1, 1]))
    assert torch.isclose(
        loss, stats[f"{speech_loss}_1ch_both"] + stats[f"{dereverb_loss}_1ch_both"]
    )


@pytest.mark.parametrize(
    "encoder, decoder",
    [
        (stft_encoder, stft_decoder),
        (stft_encoder_bultin_complex, stft_decoder),
        (conv_encoder, conv_decoder),
    ],
)
@pytest.mark.parametrize(
    "separator",
    [
        conformer_separator,
        dc_crn_separator,
        dccrn_separator,
        dprnn_separator,
        rnn_separator,
        tcn_separator,
        transformer_separator,
    ],
)
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("loss_wrappers", [[pit_wrapper, fix_order_solver]])
def test_single_channel_model(encoder, decoder, separator, training, loss_wrappers):
    if not isinstance(encoder, STFTEncoder) and isinstance(
        separator, (DCCRNSeparator, DC_CRNSeparator)
    ):
        # skip because DCCRNSeparator and DC_CRNSeparator only work
        # for complex spectrum features
        return
    inputs = torch.randn(2, 300)
    ilens = torch.LongTensor([300, 200])
    speech_refs = [torch.randn(2, 300).float(), torch.randn(2, 300).float()]
    enh_model = ESPnetEnhancementModel(
        encoder=encoder,
        separator=separator,
        decoder=decoder,
        mask_module=None,
        loss_wrappers=loss_wrappers,
    )

    if training:
        enh_model.train()
    else:
        enh_model.eval()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(2)},
    }
    loss, stats, weight = enh_model(**kwargs)


def _build_dpcl_model(loss_wrapper):
    return ESPnetEnhancementModel(
        encoder=stft_encoder,
        separator=DPCLSeparator(input_dim=17, layer=1, unit=10, dropout=0.0),
        decoder=stft_decoder,
        mask_module=None,
        loss_wrappers=[loss_wrapper],
    )


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("loss_type", ["dpcl", "mdc"])
def test_dpcl(training, loss_type):
    criterion = FrequencyDomainDPCL(loss_type=loss_type)
    enh_model = _build_dpcl_model(DPCLSolver(criterion=criterion))
    enh_model.train(training)
    inputs = torch.randn(2, 300)
    ilens = torch.LongTensor([300, 200])
    speech_refs = [torch.randn(2, 300), torch.randn(2, 300)]

    loss, stats, _ = enh_model(
        speech_mix=inputs,
        speech_mix_lengths=ilens,
        speech_ref1=speech_refs[0],
        speech_ref2=speech_refs[1],
    )

    feature, flens = stft_encoder(inputs, ilens)
    embedding = enh_model.separator(feature, flens)[2]["tf_embedding"]
    spectra = [stft_encoder(ref, ilens)[0] for ref in speech_refs]
    torch.testing.assert_close(loss[0], criterion(spectra, embedding).mean())
    loss.backward()
    assert enh_model.separator.linear.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("training", [True, False])
def test_dpcl_e2e_uniform_masks_in_stats(training):
    separator = DPCLE2ESeparator(input_dim=17, layer=1, unit=8, nonlinear="relu")
    # Reproduce a dead first stage while the second stage can still learn.
    with torch.no_grad():
        separator.linear.weight.zero_()
        separator.linear.bias.fill_(-1)
    model = ESPnetEnhancementModel(
        encoder=stft_encoder,
        separator=separator,
        decoder=stft_decoder,
        mask_module=None,
        loss_wrappers=[PITSolver(criterion=FrequencyDomainMSE())],
    ).train(training)
    a, b = torch.randn(2, 300), torch.randn(2, 300)
    loss, stats, _ = model(
        speech_mix=a + b,
        speech_mix_lengths=torch.tensor([300, 200]),
        speech_ref1=a,
        speech_ref2=b,
    )
    assert stats["dpcl_mask_deviation"].item() == 0
    assert not stats["dpcl_mask_deviation"].requires_grad
    if training:
        loss.backward()
        assert separator.enh_linear.weight.grad.abs().sum() > 0


def test_dpcl_with_spectrum_loss():
    enh_model = _build_dpcl_model(PITSolver(criterion=FrequencyDomainMSE()))
    enh_model.train()
    speech = torch.randn(2, 300)
    with pytest.raises(ValueError, match="Predicted signals are required"):
        enh_model(speech_mix=speech, speech_ref1=speech, speech_ref2=speech)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("loss_wrappers", [[pit_wrapper, fix_order_solver]])
def test_dptnet(training, loss_wrappers):
    encoder = ConvEncoder(channel=16, kernel_size=36, stride=18)
    decoder = ConvDecoder(channel=16, kernel_size=36, stride=18)

    inputs = torch.randn(2, 300)
    ilens = torch.LongTensor([300, 200])
    speech_refs = [torch.randn(2, 300).float(), torch.randn(2, 300).float()]
    enh_model = ESPnetEnhancementModel(
        encoder=encoder,
        separator=dptnet_separator,
        decoder=decoder,
        mask_module=None,
        loss_wrappers=loss_wrappers,
    )

    if training:
        enh_model.train()
    else:
        enh_model.eval()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(2)},
    }
    loss, stats, weight = enh_model(**kwargs)


@pytest.mark.parametrize("encoder, decoder", [(null_encoder, null_decoder)])
@pytest.mark.parametrize("separator", [svoice_separator])
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("loss_wrappers", [[multilayer_pit_solver]])
def test_svoice_model(encoder, decoder, separator, training, loss_wrappers):
    inputs = torch.randn(2, 300)
    ilens = torch.LongTensor([300, 200])
    speech_refs = [torch.randn(2, 300).float(), torch.randn(2, 300).float()]
    enh_model = ESPnetEnhancementModel(
        encoder=encoder,
        separator=separator,
        decoder=decoder,
        mask_module=None,
        loss_wrappers=loss_wrappers,
    )

    if training:
        enh_model.train()
    else:
        enh_model.eval()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(2)},
    }
    loss, stats, weight = enh_model(**kwargs)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("n_mics", [1, 2])
@pytest.mark.parametrize("loss_wrappers", [[pit_wrapper]])
@pytest.mark.parametrize("output_from", ["dnn1", "dnn2", "mfmcwf"])
def test_ineube(n_mics, training, loss_wrappers, output_from):
    inputs = torch.randn(1, 300, n_mics)
    ilens = torch.LongTensor([300])
    speech_refs = [torch.randn(1, 300).float(), torch.randn(1, 300).float()]
    from espnet2.enh.decoder.null_decoder import NullDecoder
    from espnet2.enh.encoder.null_encoder import NullEncoder

    encoder = NullEncoder()
    decoder = NullDecoder()
    separator = iNeuBe(
        2, mic_channels=n_mics, output_from=output_from, tcn_blocks=1, tcn_repeats=1
    )
    enh_model = ESPnetEnhancementModel(
        encoder=encoder,
        separator=separator,
        decoder=decoder,
        mask_module=None,
        loss_wrappers=loss_wrappers,
    )

    if training:
        enh_model.train()
    else:
        enh_model.eval()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(2)},
    }
    loss, stats, weight = enh_model(**kwargs)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("n_mics", [1, 2])
@pytest.mark.parametrize("loss_wrappers", [[pit_wrapper]])
def test_tfgridnet(n_mics, training, loss_wrappers):
    if n_mics == 1:
        inputs = torch.randn(1, 300)
    else:
        inputs = torch.randn(1, 300, n_mics)
    ilens = torch.LongTensor([300])
    speech_refs = [torch.randn(1, 300).float(), torch.randn(1, 300).float()]
    from espnet2.enh.decoder.null_decoder import NullDecoder
    from espnet2.enh.encoder.null_encoder import NullEncoder

    encoder = NullEncoder()
    decoder = NullDecoder()
    separator = TFGridNet(
        None,
        n_srcs=2,
        n_imics=n_mics,
        n_layers=1,
        lstm_hidden_units=64,
        emb_dim=16,
        attn_approx_qk_dim=256,
    )

    enh_model = ESPnetEnhancementModel(
        encoder=encoder,
        separator=separator,
        decoder=decoder,
        mask_module=None,
        loss_wrappers=loss_wrappers,
    )

    if training:
        enh_model.train()
    else:
        enh_model.eval()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(2)},
    }
    loss, stats, weight = enh_model(**kwargs)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("n_mics", [1, 2])
@pytest.mark.parametrize("loss_wrappers", [[pit_wrapper]])
def test_tfgridnetv2(n_mics, training, loss_wrappers):
    if n_mics == 1:
        inputs = torch.randn(1, 300)
    else:
        inputs = torch.randn(1, 300, n_mics)
    ilens = torch.LongTensor([300])
    speech_refs = [torch.randn(1, 300).float(), torch.randn(1, 300).float()]
    from espnet2.enh.decoder.null_decoder import NullDecoder
    from espnet2.enh.encoder.null_encoder import NullEncoder

    encoder = NullEncoder()
    decoder = NullDecoder()
    separator = TFGridNetV2(
        None,
        n_srcs=2,
        n_imics=n_mics,
        n_layers=1,
        lstm_hidden_units=64,
        emb_dim=16,
        attn_approx_qk_dim=256,
    )

    enh_model = ESPnetEnhancementModel(
        encoder=encoder,
        separator=separator,
        decoder=decoder,
        mask_module=None,
        loss_wrappers=loss_wrappers,
    )

    if training:
        enh_model.train()
    else:
        enh_model.eval()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(2)},
    }
    loss, stats, weight = enh_model(**kwargs)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("n_mics", [1])
@pytest.mark.parametrize("loss_wrappers", [[pit_wrapper]])
def test_tfgridnetv3(n_mics, training, loss_wrappers):
    if n_mics == 1:
        inputs = torch.randn(1, 320)
    else:
        inputs = torch.randn(1, 320, n_mics)
    ilens = torch.LongTensor([320])
    speech_refs = [torch.randn(1, 320).float(), torch.randn(1, 320).float()]

    separator = TFGridNetV3(
        None,
        n_srcs=2,
        n_imics=n_mics,
        n_layers=1,
        lstm_hidden_units=64,
        emb_dim=16,
    )

    enh_model = ESPnetEnhancementModel(
        encoder=stft_encoder_bultin_complex,
        separator=separator,
        decoder=stft_decoder,
        mask_module=None,
        loss_wrappers=loss_wrappers,
    )

    if training:
        enh_model.train()
    else:
        enh_model.eval()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(2)},
    }
    loss, stats, weight = enh_model(**kwargs)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("n_mics", [1, 2])
@pytest.mark.parametrize("num_spk", [2])
@pytest.mark.parametrize("use_builtin_complex", [True, False])
@pytest.mark.parametrize("loss_wrappers", [[pit_wrapper]])
def test_uses_forward(training, n_mics, num_spk, use_builtin_complex, loss_wrappers):
    if n_mics == 1:
        inputs = torch.randn(1, 300)
    else:
        inputs = torch.randn(1, 300, n_mics)
    ilens = torch.LongTensor([300])
    speech_refs = [torch.randn(1, 300).float(), torch.randn(1, 300).float()]

    encoder = STFTEncoder(
        n_fft=8, hop_length=2, use_builtin_complex=use_builtin_complex
    )
    decoder = STFTDecoder(n_fft=8, hop_length=2)

    separator = USESSeparator(
        input_dim=None,
        num_spk=num_spk,
        enc_channels=12,
        bottleneck_size=8,
        num_blocks=3,
        num_spatial_blocks=2,
        ref_channel=0,
        segment_size=64,
        memory_size=2,
        # Transformer-related arguments
        hidden_size=4,
        att_heads=2,
        ch_mode="tac",
        ch_att_dim=8,
    )
    enh_model = ESPnetEnhancementModel(
        encoder=encoder,
        separator=separator,
        decoder=decoder,
        mask_module=None,
        loss_wrappers=loss_wrappers,
    )

    if training:
        enh_model.train()
    else:
        enh_model.eval()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(num_spk)},
    }
    loss, stats, weight = enh_model(**kwargs)


random_speech = torch.tensor(
    [
        [
            [0.026, 0.031, 0.023, 0.029, 0.026, 0.029, 0.028, 0.027],
            [0.027, 0.031, 0.023, 0.027, 0.026, 0.028, 0.027, 0.027],
            [0.026, 0.030, 0.023, 0.026, 0.025, 0.028, 0.028, 0.028],
            [0.024, 0.028, 0.024, 0.027, 0.024, 0.027, 0.030, 0.030],
            [0.025, 0.027, 0.025, 0.028, 0.023, 0.026, 0.031, 0.031],
            [0.027, 0.026, 0.025, 0.029, 0.022, 0.026, 0.032, 0.031],
            [0.028, 0.026, 0.024, 0.031, 0.023, 0.025, 0.031, 0.029],
            [0.029, 0.024, 0.023, 0.032, 0.023, 0.024, 0.030, 0.027],
            [0.028, 0.024, 0.023, 0.030, 0.023, 0.023, 0.028, 0.027],
            [0.029, 0.026, 0.023, 0.029, 0.025, 0.024, 0.027, 0.025],
            [0.029, 0.027, 0.024, 0.026, 0.025, 0.027, 0.025, 0.025],
            [0.029, 0.031, 0.026, 0.024, 0.028, 0.028, 0.024, 0.025],
            [0.030, 0.038, 0.029, 0.023, 0.035, 0.032, 0.024, 0.026],
            [0.029, 0.040, 0.030, 0.023, 0.039, 0.039, 0.025, 0.027],
            [0.028, 0.040, 0.032, 0.025, 0.041, 0.039, 0.026, 0.028],
            [0.028, 0.041, 0.039, 0.027, 0.044, 0.041, 0.029, 0.035],
        ],
        [
            [0.015, 0.021, 0.012, 0.006, 0.028, 0.021, 0.024, 0.018],
            [0.005, 0.034, 0.036, 0.017, 0.016, 0.037, 0.011, 0.029],
            [0.011, 0.029, 0.060, 0.029, 0.045, 0.035, 0.034, 0.018],
            [0.031, 0.036, 0.040, 0.037, 0.059, 0.032, 0.035, 0.029],
            [0.031, 0.031, 0.036, 0.029, 0.058, 0.035, 0.039, 0.045],
            [0.050, 0.038, 0.052, 0.052, 0.059, 0.044, 0.055, 0.045],
            [0.025, 0.054, 0.054, 0.047, 0.043, 0.059, 0.045, 0.060],
            [0.042, 0.056, 0.073, 0.029, 0.048, 0.063, 0.051, 0.049],
            [0.053, 0.048, 0.045, 0.052, 0.039, 0.045, 0.031, 0.053],
            [0.054, 0.044, 0.053, 0.031, 0.062, 0.050, 0.048, 0.046],
            [0.053, 0.036, 0.075, 0.046, 0.073, 0.052, 0.045, 0.030],
            [0.039, 0.025, 0.061, 0.046, 0.064, 0.032, 0.027, 0.033],
            [0.053, 0.032, 0.052, 0.033, 0.052, 0.029, 0.026, 0.017],
            [0.054, 0.034, 0.054, 0.033, 0.045, 0.043, 0.024, 0.018],
            [0.031, 0.025, 0.043, 0.016, 0.051, 0.040, 0.023, 0.030],
            [0.008, 0.023, 0.024, 0.019, 0.032, 0.024, 0.012, 0.027],
        ],
    ],
    dtype=torch.double,
)


pit_wrapper = PITSolver(criterion=FrequencyDomainMSE(compute_on_mask=True))


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("mask_type", ["IBM", "IRM", "IAM", "PSM", "PSM^2"])
@pytest.mark.parametrize(
    "loss_type", ["mask_mse", "magnitude", "spectrum", "spectrum_log"]
)
@pytest.mark.parametrize("num_spk", [1, 2, 3])
@pytest.mark.parametrize("use_builtin_complex", [True, False])
@pytest.mark.parametrize("loss_wrappers", [[pit_wrapper]])
def test_forward_with_beamformer_net(
    training, mask_type, loss_type, num_spk, use_builtin_complex, loss_wrappers
):
    # Skip some testing cases
    if not loss_type.startswith("mask") and mask_type != "IBM":
        # `mask_type` has no effect when `loss_type` is not "mask..."
        return
    if not use_builtin_complex:
        # non-builtin complex support is deprecated in PyTorch 1.12.1+
        pytest.skip("non-builtin complex is deprecated on torch>=1.12.1")

    ch = 3
    inputs = random_speech[..., :ch].float()
    ilens = torch.LongTensor([16, 12])
    speech_refs = [torch.randn(2, 16, dtype=torch.float) for spk in range(num_spk)]
    noise_ref1 = torch.randn(2, 16, ch, dtype=torch.float)
    dereverb_ref1 = torch.randn(2, 16, ch, dtype=torch.float)
    encoder = STFTEncoder(
        n_fft=8, hop_length=2, use_builtin_complex=use_builtin_complex
    )
    decoder = STFTDecoder(n_fft=8, hop_length=2)

    beamformer = NeuralBeamformer(
        input_dim=5,
        loss_type=loss_type,
        num_spk=num_spk,
        use_wpe=True,
        wlayers=2,
        wunits=2,
        wprojs=2,
        use_dnn_mask_for_wpe=True,
        multi_source_wpe=True,
        use_beamformer=True,
        blayers=2,
        bunits=2,
        bprojs=2,
        badim=2,
        ref_channel=0,
        use_noise_mask=False,
        beamformer_type="mvdr_souden",
        use_torchaudio_api=True,
    )
    enh_model = ESPnetEnhancementModel(
        encoder=encoder,
        decoder=decoder,
        separator=beamformer,
        mask_module=None,
        loss_type=loss_type,
        mask_type=mask_type,
        loss_wrappers=loss_wrappers,
    )
    if training:
        enh_model.train()
    else:
        enh_model.eval()

    kwargs = {
        "speech_mix": inputs,
        "speech_mix_lengths": ilens,
        **{"speech_ref{}".format(i + 1): speech_refs[i] for i in range(num_spk)},
        "dereverb_ref1": dereverb_ref1,
    }
    loss, stats, weight = enh_model(**kwargs)
    if mask_type in ("IBM", "IRM"):
        loss, stats, weight = enh_model(**kwargs, noise_ref1=noise_ref1)
