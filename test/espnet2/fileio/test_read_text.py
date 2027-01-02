import logging
from pathlib import Path

import numpy as np
import pytest

from espnet2.fileio.read_text import (
    RandomTextReader,
    load_num_sequence_text,
    read_2columns_text,
    read_label,
    read_multi_columns_text,
)


def test_read_2columns_text(tmp_path: Path):
    p = tmp_path / "dummy.scp"
    with p.open("w") as f:
        f.write("abc /some/path/a.wav\n")
        f.write("def /some/path/b.wav\n")
        f.write("ghi\n")
    d = read_2columns_text(p)
    assert d == {"abc": "/some/path/a.wav", "def": "/some/path/b.wav", "ghi": ""}


@pytest.mark.parametrize("return_unsplit", [True, False])
def test_multi_columns_text(tmp_path: Path, return_unsplit):
    p = tmp_path / "dummy.scp"
    with p.open("w") as f:
        f.write("abc /some/path/a.wav /some/path/a2.wav\n")
        f.write("def /some/path/b.wav\n")
        f.write("ghi\n")
    d, d2 = read_multi_columns_text(p, return_unsplit=return_unsplit)
    assert d == {
        "abc": ["/some/path/a.wav", "/some/path/a2.wav"],
        "def": ["/some/path/b.wav"],
        "ghi": [""],
    }

    if d2 is not None:
        assert d2 == {
            "abc": "/some/path/a.wav /some/path/a2.wav",
            "def": "/some/path/b.wav",
            "ghi": "",
        }


def test_read_2columns_text_duplicated(tmp_path: Path):
    p = tmp_path / "dummy.scp"
    with p.open("w") as f:
        f.write("abc /some/path/a.wav\n")
        f.write("abc /some/path/b.wav\n")
    with pytest.raises(RuntimeError):
        read_2columns_text(p)


@pytest.mark.parametrize(
    "loader_type", ["text_int", "text_float", "csv_int", "csv_float", "dummy"]
)
def test_load_num_sequence_text(loader_type: str, tmp_path: Path):
    p = tmp_path / "dummy.txt"
    if "csv" in loader_type:
        delimiter = ","
    else:
        delimiter = " "

    with p.open("w") as f:
        f.write("abc " + delimiter.join(["0", "1", "2"]) + "\n")
        f.write("def " + delimiter.join(["3", "4", "5"]) + "\n")
    desired = {"abc": np.array([0, 1, 2]), "def": np.array([3, 4, 5])}
    if loader_type == "dummy":
        with pytest.raises(ValueError):
            load_num_sequence_text(p, loader_type=loader_type)
        return
    else:
        target = load_num_sequence_text(p, loader_type=loader_type)
    for k in desired:
        np.testing.assert_array_equal(target[k], desired[k])


@pytest.mark.parametrize("loader_type", ["text_int", "text_float"])
def test_load_num_sequence_text_any_whitespace(loader_type: str, tmp_path: Path):
    p = tmp_path / "dummy.txt"
    with p.open("w") as f:
        f.write("abc 0\t1  2\n")
    target = load_num_sequence_text(p, loader_type=loader_type)
    np.testing.assert_array_equal(target["abc"], np.array([0, 1, 2]))


@pytest.mark.parametrize("loader_type", ["text_int", "csv_int"])
def test_load_num_sequence_text_key_without_values(loader_type: str, tmp_path: Path):
    p = tmp_path / "dummy.txt"
    with p.open("w") as f:
        f.write("abc\n")
    with pytest.raises(ValueError):
        load_num_sequence_text(p, loader_type=loader_type)


def test_load_num_sequence_text_invalid_logs_key(tmp_path: Path, caplog):
    p = tmp_path / "dummy.txt"
    with p.open("w") as f:
        f.write("abc 1,x\n")
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError):
        load_num_sequence_text(p)
    assert 'id="abc"' in caplog.text


def test_load_num_sequence_text_invalid(tmp_path: Path):
    p = tmp_path / "dummy.txt"
    with p.open("w") as f:
        f.write("abc 12.3.3.,4.44\n")
    with pytest.raises(ValueError):
        load_num_sequence_text(p)

    with p.open("w") as f:
        f.write("abc 1 2\n")
        f.write("abc 2 4\n")
    with pytest.raises(RuntimeError):
        load_num_sequence_text(p)


def test_read_label(tmp_path: Path):
    p = tmp_path / "dummy.text"
    with p.open("w") as f:
        f.write("abc 0.5 1.2 a 1.2 1.5 b\n")
    label = read_label(p)
    assert label == {"abc": [["0.5", "1.2", "a"], ["1.2", "1.5", "b"]]}


@pytest.mark.parametrize("dirname", ["train", "train-clean-100"])
def test_random_text_reader(tmp_path: Path, dirname):
    d = tmp_path / dirname
    d.mkdir()
    text, scp = d / "unpaired_text", d / "unpaired_text.scp"
    text.write_bytes(b"hello\nworld\n")
    scp.write_bytes(b"2\n0005\n0611\n")
    reader = RandomTextReader(f"{text}-{scp}")
    assert len(reader) == 2
    assert {reader["dummy"] for _ in range(100)} == {"hello", "world"}


def test_random_text_reader_missing_file(tmp_path: Path):
    text = tmp_path / "unpaired-text"
    text.write_bytes(b"hello\n")
    with pytest.raises(FileNotFoundError, match="two existing files"):
        RandomTextReader(f"{text}-{tmp_path / 'missing.scp'}")
