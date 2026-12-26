import pytest

from espnet2.tasks.st import STTask


@pytest.mark.parametrize(
    "options, expected",
    [
        ([], 0.0),
        (["--ctc_sample_rate", "0.1"], 0.1),
        (["--model_conf", "ctc_sample_rate=0.2"], 0.2),
        (["--ctc_sample_rate", "0.1", "--model_conf", "ctc_sample_rate=0.2"], 0.1),
    ],
)
def test_ctc_sample_rate_reaches_the_model(tmp_path, options, expected):
    """Both ways to set the CTC sampling rate configure the built model."""
    token_list = tmp_path / "tokens.txt"
    token_list.write_text("<blank>\n<unk>\na\n<sos/eos>\n")
    small = "{output_size: 4, attention_heads: 2, linear_units: 4, num_blocks: 1}"
    args = STTask.get_parser().parse_args(
        ["--token_list", str(token_list), "--src_token_list", str(token_list)]
        + ["--output_dir", str(tmp_path), "--input_size", "20"]
        + ["--encoder", "transformer", "--encoder_conf", small]
        + ["--decoder", "transformer"]
        + ["--decoder_conf", "{attention_heads: 2, linear_units: 4, num_blocks: 1}"]
        + options
    )
    assert STTask.build_model(args).ctc_sample_rate == expected
