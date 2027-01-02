"""Train every separator that the enhancement task offers, as a recipe does.

The tests of a separator alone do not show whether ESPnetEnhancementModel can
train it. A separator without an entry in SEPARATORS fails the first test.
"""

import pytest
import torch

from espnet2.enh.espnet_model import ESPnetEnhancementModel
from espnet2.tasks.enh import (
    criterion_choices,
    decoder_choices,
    encoder_choices,
    loss_wrapper_choices,
    separator_choices,
)

STFT = ("stft", {"n_fft": 32, "hop_length": 16})
CONV = ("conv", {"channel": 16, "kernel_size": 36, "stride": 18})
SAME = ("same", {})

PIT_SPECTRUM = ("pit", "mse", {})
PIT_WAVEFORM = ("pit", "si_snr", {})

TRANSFORMER = {"adim": 8, "aheads": 2, "layers": 1, "linear_units": 10}
TFGRIDNET = {
    "n_layers": 1,
    "lstm_hidden_units": 8,
    "attn_n_head": 2,
    "emb_dim": 8,
    "emb_ks": 4,
    "emb_hs": 4,
}
USES = {
    "enc_channels": 16,
    "bottleneck_size": 8,
    "num_blocks": 2,
    "num_spatial_blocks": 1,
    "segment_size": 4,
    "memory_size": 2,
    "hidden_size": 8,
    "att_heads": 2,
    "ch_att_dim": 8,
}

# name: (encoder and decoder, separator_conf, (wrapper, criterion, conf), channels)
SEPARATORS = {
    "bsrnn": (
        STFT,
        {"num_channels": 8, "num_layers": 1, "subbands": [(0, 7), (8, 16)]},
        PIT_SPECTRUM,
        1,
    ),
    "conformer": (STFT, TRANSFORMER, PIT_SPECTRUM, 1),
    "dan": (STFT, {"layer": 1, "unit": 8, "emb_D": 4}, PIT_SPECTRUM, 1),
    "dc_crn": (
        STFT,
        {"input_channels": [2, 4, 4], "enc_layers": 2},
        PIT_SPECTRUM,
        1,
    ),
    "dccrn": (
        STFT,
        {"num_spk": 2, "rnn_layer": 1, "rnn_units": 8, "kernel_num": [4, 4]},
        PIT_SPECTRUM,
        1,
    ),
    "dpcl": (
        STFT,
        {"layer": 1, "unit": 8, "emb_D": 4},
        ("dpcl", "dpcl", {"loss_type": "dpcl"}),
        1,
    ),
    "dpcl_e2e": (
        STFT,
        {"layer": 1, "unit": 8, "emb_D": 4, "max_iteration": 2},
        PIT_SPECTRUM,
        1,
    ),
    "dprnn": (CONV, {"layer": 1, "unit": 8, "segment_size": 4}, PIT_WAVEFORM, 1),
    "dptnet": (
        CONV,
        {"layer": 1, "unit": 8, "att_heads": 2, "segment_size": 4},
        PIT_WAVEFORM,
        1,
    ),
    "fasnet": (
        SAME,
        {
            "enc_dim": 8,
            "feature_dim": 8,
            "hidden_dim": 8,
            "layer": 1,
            "segment_size": 4,
            "num_spk": 2,
            "win_len": 2,
            "context_len": 2,
            "fasnet_type": "ifasnet",
        },
        PIT_WAVEFORM,
        2,
    ),
    "ineube": (
        SAME,
        {
            "mic_channels": 2,
            "n_fft": 32,
            "stride": 16,
            "hid_chans": 4,
            "hid_chans_dense": 4,
            "tcn_repeats": 1,
            "tcn_blocks": 1,
            "tcn_channels": 8,
        },
        PIT_WAVEFORM,
        2,
    ),
    "rnn": (STFT, {"layer": 1, "unit": 8}, PIT_SPECTRUM, 1),
    "skim": (CONV, {"layer": 1, "unit": 8, "segment_size": 4}, PIT_WAVEFORM, 1),
    "svoice": (
        SAME,
        {"enc_dim": 8, "kernel_size": 8, "hidden_size": 8, "num_layers": 2},
        ("multilayer_pit", "si_snr", {}),
        1,
    ),
    "tcn": (
        CONV,
        {"layer": 2, "stack": 1, "bottleneck_dim": 8, "hidden_dim": 8},
        PIT_WAVEFORM,
        1,
    ),
    "tfgridnet": (SAME, {"n_fft": 32, "stride": 16, **TFGRIDNET}, PIT_WAVEFORM, 1),
    "tfgridnetv2": (SAME, {"n_fft": 32, "stride": 16, **TFGRIDNET}, PIT_WAVEFORM, 1),
    "tfgridnetv3": (STFT, TFGRIDNET, PIT_SPECTRUM, 1),
    "transformer": (STFT, TRANSFORMER, PIT_SPECTRUM, 1),
    "uses": (STFT, USES, PIT_SPECTRUM, 1),
    "uses2": (STFT, USES, PIT_SPECTRUM, 1),
    "wpe_beamformer": (
        STFT,
        {
            "loss_type": "spectrum",
            "ref_channel": 0,
            "blayers": 1,
            "bunits": 8,
            "bprojs": 8,
            "badim": 8,
        },
        PIT_SPECTRUM,
        2,
    ),
}

# asteroid needs a package that the CI does not install.
# tcn_nomask returns features for the joint training with diarization.
NOT_TRAINED_HERE = {"asteroid", "tcn_nomask"}


def _build_model(name):
    (codec, codec_conf), separator_conf, (wrapper, criterion, conf), _ = SEPARATORS[
        name
    ]
    encoder = encoder_choices.get_class(codec)(**codec_conf)
    return ESPnetEnhancementModel(
        encoder=encoder,
        separator=separator_choices.get_class(name)(
            encoder.output_dim, **separator_conf
        ),
        decoder=decoder_choices.get_class(codec)(**codec_conf),
        mask_module=None,
        loss_wrappers=[
            loss_wrapper_choices.get_class(wrapper)(
                criterion=criterion_choices.get_class(criterion)(**conf)
            )
        ],
    )


def _batch(num_spk, channels):
    def signal():
        x = torch.randn(2, 640) if channels == 1 else torch.randn(2, 640, channels)
        x[1, 480:] = 0
        return x

    refs = {f"speech_ref{n + 1}": signal() for n in range(num_spk)}
    noise = signal()
    return {
        "speech_mix": sum(refs.values()) + noise,
        "speech_mix_lengths": torch.tensor([640, 480]),
        "noise_ref1": noise,
        **refs,
    }


def test_every_separator_has_a_training_test():
    assert set(SEPARATORS) | NOT_TRAINED_HERE == set(separator_choices.classes)


@pytest.mark.parametrize("name", sorted(SEPARATORS))
def test_separator_trains_validates_and_enhances(name):
    torch.manual_seed(0)
    model = _build_model(name)
    batch = _batch(model.num_spk, channels=SEPARATORS[name][-1])

    model.train()
    loss, _, _ = model(**batch)
    loss.mean().backward()
    grads = [p.grad for p in model.separator.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)

    model.eval()
    with torch.no_grad():
        assert torch.isfinite(model(**batch)[0]).all()
        feature, flens = model.encoder(batch["speech_mix"], batch["speech_mix_lengths"])
        enhanced = model.separator(feature, flens)[0]
    assert len(enhanced) == model.num_spk
