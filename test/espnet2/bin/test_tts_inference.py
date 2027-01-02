import math
import string
from argparse import ArgumentParser
from pathlib import Path

import pytest
import torch

from espnet2.bin.tts_inference import Text2Speech, get_parser, main
from espnet2.tasks.tts import TTSTask


def test_get_parser():
    assert isinstance(get_parser(), ArgumentParser)


def test_main():
    with pytest.raises(SystemExit):
        main()


@pytest.fixture()
def token_list(tmp_path: Path):
    with (tmp_path / "tokens.txt").open("w") as f:
        f.write("<blank>\n")
        for c in string.ascii_letters:
            f.write(f"{c}\n")
        f.write("<unk>\n")
        f.write("<sos/eos>\n")
    return tmp_path / "tokens.txt"


@pytest.fixture()
def config_file(tmp_path: Path, token_list):
    # Write default configuration file
    TTSTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path),
            "--token_list",
            str(token_list),
            "--token_type",
            "char",
            "--cleaner",
            "none",
            "--g2p",
            "none",
            "--normalize",
            "none",
        ]
    )
    return tmp_path / "config.yaml"


@pytest.mark.execution_timeout(30)  # Increase timeout for Numba compilation
def test_Text2Speech(config_file):
    text2speech = Text2Speech(train_config=config_file)

    # Add a warm-up call to trigger Numba compilation
    try:
        text2speech("test")
    except Exception:
        # Ignore errors in warm-up
        pass

    # Actual test
    text = "aiueo"
    text2speech(text)


@pytest.mark.parametrize(
    "tts, tts_conf, n_images",
    [
        ("tacotron2", [], 1),  # att_w is 2-D: one image
        # att_w is 4-D (layers, heads, ...): one image per layer and head
        ("transformer", [], 6 * 4),
        ("transformer", ["--tts_conf", "dlayers=1"], 1 * 4),
        ("transformer", ["--tts_conf", "aheads=1"], 6 * 1),
    ],
)
@pytest.mark.execution_timeout(60)
def test_inference_plots_each_attention_map(
    tmp_path, token_list, monkeypatch, tts, tts_conf, n_images
):
    """inference() draws one image per attention map into att_ws/<key>.png."""
    from matplotlib.axes import Axes

    TTSTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "exp"),
            "--token_list",
            str(token_list),
            "--token_type",
            "char",
            "--cleaner",
            "none",
            "--g2p",
            "none",
            "--normalize",
            "none",
            "--tts",
            tts,
            *tts_conf,
        ]
    )
    (tmp_path / "text").write_text("utt1 aiueo\n")

    images = []
    imshow = Axes.imshow

    def recording_imshow(self, x, *args, **kwargs):
        images.append(x.shape)
        return imshow(self, x, *args, **kwargs)

    monkeypatch.setattr(Axes, "imshow", recording_imshow)
    main(
        [
            "--output_dir",
            str(tmp_path / "out"),
            "--train_config",
            str(tmp_path / "exp" / "config.yaml"),
            "--data_path_and_name_and_type",
            f"{tmp_path / 'text'},text,text",
            "--maxlenratio",
            "2.0",
            "--num_workers",
            "0",
        ]
    )

    assert (tmp_path / "out" / "att_ws" / "utt1.png").exists()
    assert len(images) == n_images
    # Each image is one (output length, input length) map over the 6 tokens.
    assert len(set(images)) == 1
    assert images[0][1] == 6


SMALL_TRANSFORMER = "adim: 8, aheads: 2, elayers: 1, eunits: 8"
SMALL_FASTSPEECH2 = "{" + SMALL_TRANSFORMER + ", dlayers: 1, dunits: 8}"
SMALL_TACOTRON2 = (
    "{embed_dim: 8, eunits: 8, econv_chans: 8, dunits: 8, prenet_units: 8,"
    " postnet_chans: 8, adim: 8, aconv_chans: 4}"
)
SMALL_VOCODER = (
    "{channels: 16, upsample_scales: [2], upsample_kernel_sizes: [4],"
    " resblock_kernel_sizes: [3], resblock_dilations: [[1]]}"
)


def build_text2speech(tmp_path, token_list, tts, tts_conf, **kwargs):
    TTSTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "exp"),
            "--token_list",
            str(token_list),
            "--token_type",
            "char",
            "--cleaner",
            "none",
            "--g2p",
            "none",
            "--normalize",
            "none",
            "--tts",
            tts,
            "--tts_conf",
            tts_conf,
        ]
    )
    return Text2Speech(train_config=tmp_path / "exp" / "config.yaml", **kwargs)


@pytest.mark.parametrize(
    "tts, tts_conf",
    [
        (
            "prodiff",
            "{" + SMALL_TRANSFORMER + ", denoiser_layers: 1, denoiser_channels: 8,"
            " diffusion_steps: 2}",
        ),
        (
            "joint_text2wav",
            "{text2mel_type: fastspeech2, text2mel_params: "
            + SMALL_FASTSPEECH2
            + ", vocoder_params: "
            + SMALL_VOCODER
            + "}",
        ),
    ],
)
@pytest.mark.execution_timeout(60)
def test_speed_control_alpha(tmp_path, token_list, tts, tts_conf):
    text2speech = build_text2speech(
        tmp_path, token_list, tts, tts_conf, speed_control_alpha=2.0
    )
    model = text2speech.tts
    if tts == "joint_text2wav":
        model = model.generator["text2mel"]
    # Predict 3 frames for every token, whatever the input is
    with torch.no_grad():
        model.duration_predictor.linear.weight.zero_()
        model.duration_predictor.linear.bias.fill_(math.log(4.0))

    output = text2speech("aiueo")

    # (5 characters + <eos>) x 3 frames x alpha
    assert output["feat_gen"].shape[0] == 36


@pytest.mark.execution_timeout(60)
def test_joint_text2wav_tacotron2_options(tmp_path, token_list):
    text2speech = build_text2speech(
        tmp_path,
        token_list,
        "joint_text2wav",
        "{text2mel_type: tacotron2, text2mel_params: "
        + SMALL_TACOTRON2
        + ", vocoder_params: "
        + SMALL_VOCODER
        + "}",
        # a stop probability never reaches 1.0, so only maxlenratio ends decoding
        threshold=1.0,
        maxlenratio=2.0,
        use_att_constraint=True,
        backward_window=1,
        forward_window=2,
    )

    output = text2speech("aiueo")

    # (5 characters + <eos>) x maxlenratio
    assert output["feat_gen"].shape[0] == 12
    # The first output frame attends only to the first forward_window tokens
    assert (output["att_w"][0, :2] > 0).all()
    assert (output["att_w"][0, 2:] == 0).all()


@pytest.mark.execution_timeout(60)
def test_jets_speed_control_alpha(tmp_path, token_list):
    text2speech = build_text2speech(
        tmp_path,
        token_list,
        "jets",
        "{generator_params: {adim: 8, aheads: 2, elayers: 1, eunits: 8, dlayers: 1,"
        " dunits: 8, generator_channels: 16, generator_global_channels: -1,"
        " generator_upsample_scales: [4, 4], generator_upsample_kernel_sizes: [8, 8],"
        " generator_resblock_kernel_sizes: [3], generator_resblock_dilations: [[1]]}}",
        speed_control_alpha=2.0,
    )
    # Predict 3 frames for every token, whatever the input is
    predictor = text2speech.tts.generator.duration_predictor
    with torch.no_grad():
        predictor.linear.weight.zero_()
        predictor.linear.bias.fill_(math.log(4.0))

    output = text2speech("aiueo")

    # 3 frames x alpha for each of the 5 characters
    assert output["duration"].tolist() == [6] * 5
    # The vocoder generates 4 x 4 samples per frame
    assert output["wav"].shape[0] == 30 * 16
