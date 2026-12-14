import string
from argparse import ArgumentParser
from pathlib import Path

import pytest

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
