import pytest

from espnet2.bin.split_scps import split_scps


def test_duplicate_output_names(tmp_path):
    text = tmp_path / "text"
    samples = tmp_path / "utt2num_samples"
    text.write_text("a hello\nb world\n", encoding="utf-8")
    samples.write_text("a 100\nb 200\n", encoding="utf-8")
    output_dir = tmp_path / "out"

    with pytest.raises(RuntimeError, match="names are duplicated"):
        split_scps(
            scps=[str(text), str(samples)],
            num_splits=2,
            names=["transcript", "transcript"],
            output_dir=str(output_dir),
            log_level="ERROR",
        )
    assert not output_dir.exists()
