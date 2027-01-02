import math
import string
from argparse import ArgumentParser
from pathlib import Path

import pytest
import torch

from espnet2.bin.svs_inference import SingingGenerate, get_parser, main
from espnet2.tasks.gan_svs import GANSVSTask
from espnet2.tasks.svs import SVSTask


def test_get_parser():
    assert isinstance(get_parser(), ArgumentParser)


@pytest.mark.parametrize("value, expected", [("false", False), ("true", True)])
def test_get_parser_bool_flag(value, expected):
    args = get_parser().parse_args(
        [
            "--output_dir",
            "out",
            "--data_path_and_name_and_type",
            "dummy,speech,sound",
            "--use_singomd",
            value,
        ]
    )
    assert args.use_singomd is expected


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
    SVSTask.main(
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
            "--feats_extract_conf",
            "hop_length=256",
        ]
    )
    return tmp_path / "config.yaml"


@pytest.mark.execution_timeout(10)
def test_SingingGenerate(config_file):
    svs = SingingGenerate(train_config=config_file)

    phn_dur = [
        [0.0, 0.219],
        [0.219, 0.50599998],
        [0.50599998, 0.71399999],
        [0.71399999, 1.097],
        [1.097, 1.28799999],
        [1.28799999, 1.98300004],
    ]
    phn = ["sh", "i", "q", "v", "n", "i"]
    score = [
        [0, 0.50625, "sh_i", 58, "sh_i"],
        [0.50625, 1.09728, "q_v", 56, "q_v"],
        [1.09728, 1.9832100000000001, "n_i", 53, "n_i"],
    ]
    tempo = 70
    tmp = {}
    tmp["label"] = phn_dur, phn
    tmp["score"] = tempo, score
    default_inp = tmp

    svs(text=default_inp)


SMALL_XIAOICE = (
    "{adim: 8, aheads: 2, elayers: 1, eunits: 8, dlayers: 1, dunits: 8,"
    " postnet_layers: 0}"
)
SMALL_NAIVE_RNN_DP = (
    "{embed_dim: 8, eprenet_conv_layers: 0, elayers: 1, eunits: 8, dlayers: 1,"
    " dunits: 8, postnet_layers: 0}"
)
SMALL_JOINT = (
    "{score2mel_type: xiaoice, score2mel_params: "
    + SMALL_XIAOICE
    + ", vocoder_params: {channels: 16, upsample_scales: [2],"
    " upsample_kernel_sizes: [4], resblock_kernel_sizes: [3],"
    " resblock_dilations: [[1]]}}"
)
SMALL_VITS = (
    "{sampling_rate: 24000, generator_type: visinger, vocoder_generator_type: hifigan,"
    " generator_params: {hidden_channels: 8, global_channels: -1,"
    " text_encoder_attention_heads: 2, text_encoder_ffn_expand: 2,"
    " text_encoder_blocks: 1, decoder_channels: 16, decoder_upsample_scales: [4, 4],"
    " decoder_upsample_kernel_sizes: [8, 8], decoder_resblock_kernel_sizes: [3],"
    " decoder_resblock_dilations: [[1]], posterior_encoder_layers: 1, flow_flows: 1,"
    " flow_layers: 1, use_phoneme_predictor: false},"
    " discriminator_params: {scales: 1, periods: [2]}}"
)
# Three notes of two phones
SCORE = [
    [0, 0.5, "sh_i", 58, "sh_i"],
    [0.5, 1.0, "q_v", 56, "q_v"],
    [1.0, 2.0, "n_i", 53, "n_i"],
]
LABEL = (
    [[0.0, 0.2], [0.2, 0.5], [0.5, 0.7], [0.7, 1.0], [1.0, 1.2], [1.2, 2.0]],
    ["sh", "i", "q", "v", "n", "i"],
)


def build_singing_generate(tmp_path, token_list, task, svs, svs_conf, **kwargs):
    task.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "exp"),
            "--token_list",
            str(token_list),
            "--token_type",
            "phn",
            "--cleaner",
            "none",
            "--g2p",
            "none",
            "--normalize",
            "none",
            "--score_feats_extract",
            "syllable_score_feats",
            "--feats_extract_conf",
            "hop_length=256",
            "--svs",
            svs,
            "--svs_conf",
            svs_conf,
        ]
    )
    return SingingGenerate(
        train_config=tmp_path / "exp" / "config.yaml",
        svs_task="svs" if task is SVSTask else "gan_svs",
        **kwargs,
    )


@pytest.mark.parametrize(
    "svs, svs_conf",
    [
        ("xiaoice", SMALL_XIAOICE),
        ("naive_rnn_dp", SMALL_NAIVE_RNN_DP),
        ("toksing", SMALL_XIAOICE),
        ("joint_score2wav", SMALL_JOINT),
    ],
)
@pytest.mark.execution_timeout(60)
def test_speed_control_alpha(tmp_path, token_list, svs, svs_conf):
    svs_model = build_singing_generate(
        tmp_path, token_list, SVSTask, svs, svs_conf, speed_control_alpha=2.0
    )
    model = svs_model.svs
    if svs == "joint_score2wav":
        model = model.generator["score2mel"]
    # Predict 3 frames for every phone, whatever the input is
    with torch.no_grad():
        model.duration_predictor.linear.weight.zero_()
        model.duration_predictor.linear.bias.fill_(math.log(4.0))

    output = svs_model(text={"label": LABEL, "score": (70, SCORE)})

    # 6 phones x 3 frames x alpha
    assert output["feat_gen"].shape[0] == 36


@pytest.mark.execution_timeout(60)
def test_vits_speed_control_alpha(tmp_path, token_list):
    svs = build_singing_generate(
        tmp_path, token_list, GANSVSTask, "vits", SMALL_VITS, speed_control_alpha=2.0
    )
    # Predict 2.4 frames for every phone, whatever the input is
    generator = svs.svs.generator
    seconds = 2.4 * generator.hop_length / generator.sample_rate
    with torch.no_grad():
        generator.duration_predictor.proj.weight.zero_()
        generator.duration_predictor.proj.bias.fill_(math.log(1 + seconds))

    def num_frames(text, **decode_conf):
        # The vocoder generates 4 x 4 samples per frame
        return svs(text=text, decode_conf=decode_conf)["wav"].shape[0] / 16

    # Without a label, the durations are predicted and rounded up to a frame
    text = {"text": tuple(LABEL[1]), "score": (70, SCORE)}
    assert num_frames(text) == 6 * 5
    assert num_frames(text, alpha=1.0) == 6 * 3

    # With a label, the durations come from the label
    text = {"label": LABEL, "score": (70, SCORE)}
    label_frames = num_frames(text, alpha=1.0)
    assert num_frames(text) == 2 * label_frames
    # Every phone keeps at least one frame
    assert num_frames(text, alpha=0.001) == 6
