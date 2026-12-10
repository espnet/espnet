import logging
from argparse import ArgumentParser

import pytest

from espnet2.bin.tokenize_text import field2slice, get_parser, main


def test_get_parser():
    assert isinstance(get_parser(), ArgumentParser)


def test_main():
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize(
    "field,expected",
    [
        ("2", ["b"]),
        ("1", ["a"]),
        ("2-", ["b", "c", "d"]),
        ("2-3", ["b", "c"]),
        ("-2", ["a", "b"]),
    ],
)
def test_field2slice(field, expected):
    # Same columns as `cut -f <field>`
    assert ["a", "b", "c", "d"][field2slice(field)] == expected


@pytest.mark.parametrize(
    "text,vocabulary_size,symbol,expected",
    [
        ("a<tag>b", 0, "<tag>:1", ["<unk>", "<tag>", "a", "b"]),
        ("abc", 3, "<tag>:1", ["<unk>", "<tag>", "a"]),
        ("a<tag>b", 3, "<tag>:1", ["<unk>", "<tag>", "a"]),
        ("a<tag>b", 0, "<tag>:-1", ["<unk>", "a", "b", "<tag>"]),
    ],
)
def test_write_vocabulary_nonsplit_symbol(
    tmp_path, text, vocabulary_size, symbol, expected
):
    input_path = tmp_path / "text"
    output_path = tmp_path / "tokens"
    input_path.write_text(text + "\n", encoding="utf-8")

    main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--token_type",
            "char",
            "--write_vocabulary",
            "true",
            "--vocabulary_size",
            str(vocabulary_size),
            "--add_symbol",
            "<unk>:0",
            "--add_nonsplit_symbol",
            symbol,
        ]
    )

    assert output_path.read_text(encoding="utf-8").splitlines() == expected


def test_write_vocabulary_too_small_for_nonsplit_symbol(tmp_path):
    input_path = tmp_path / "text"
    output_path = tmp_path / "tokens"
    input_path.write_text("abc\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="vocabulary_size is too small: 1"):
        main(
            [
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--token_type",
                "char",
                "--write_vocabulary",
                "true",
                "--vocabulary_size",
                "1",
                "--add_symbol",
                "<unk>:0",
                "--add_nonsplit_symbol",
                "<tag>:1",
            ]
        )


def test_write_vocabulary_oov_rate_counts_nonsplit_symbol(tmp_path, caplog):
    input_path = tmp_path / "text"
    output_path = tmp_path / "tokens"
    input_path.write_text("a<tag>b\n", encoding="utf-8")

    with caplog.at_level(logging.INFO):
        main(
            [
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--token_type",
                "char",
                "--write_vocabulary",
                "true",
                "--add_symbol",
                "<unk>:0",
                "--add_nonsplit_symbol",
                "<tag>:1",
            ]
        )

    assert "OOV rate = 0.0 %" in caplog.text


def _write_vocabulary(tmp_path, text, args):
    input_path = tmp_path / "text"
    output_path = tmp_path / "tokens"
    input_path.write_text(text + "\n", encoding="utf-8")
    main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--write_vocabulary",
            "true",
        ]
        + args
    )
    return output_path.read_text(encoding="utf-8").splitlines()


def test_write_vocabulary_asr_sot_symbols(tmp_path):
    # The add_symbol / add_nonsplit_symbol arguments asr.sh passes for SOT
    tokens = _write_vocabulary(
        tmp_path,
        "ab<sc>ba",
        [
            "--token_type",
            "char",
            "--add_symbol",
            "<blank>:0",
            "--add_symbol",
            "<unk>:1",
            "--add_symbol",
            "<sos/eos>:-1",
            "--add_nonsplit_symbol",
            "<sc>:2",
        ],
    )
    assert tokens == ["<blank>", "<unk>", "<sc>", "a", "b", "<sos/eos>"]


@pytest.mark.parametrize(
    "text, token_type, symbol, expected",
    [
        ("a <unk> b a", "word", "<unk>:0", ["<unk>", "a", "b"]),
        ("ab a", "char", "<space>:1", ["<unk>", "<space>", "a", "b"]),
    ],
)
def test_write_vocabulary_add_symbol_in_text(
    tmp_path, text, token_type, symbol, expected
):
    args = ["--token_type", token_type]
    if symbol != "<unk>:0":
        args += ["--add_symbol", "<unk>:0"]
    args += ["--add_symbol", symbol]
    assert _write_vocabulary(tmp_path, text, args) == expected


def test_write_vocabulary_s2t_symbol_order(tmp_path):
    # The add_symbol order s2t.sh passes
    tokens = _write_vocabulary(
        tmp_path,
        "ab",
        [
            "--token_type",
            "char",
            "--add_symbol",
            "<blank>:0",
            "--add_symbol",
            "<unk>:1",
            "--add_symbol",
            "<na>:-1",
            "--add_symbol",
            "<eos>:-2",
            "--add_symbol",
            "<sos>:-3",
        ],
    )
    assert tokens == ["<blank>", "<unk>", "a", "b", "<sos>", "<eos>", "<na>"]


def test_write_vocabulary_nonsplit_symbol_below_cutoff(tmp_path):
    tokens = _write_vocabulary(
        tmp_path,
        "aab<tag>",
        [
            "--token_type",
            "char",
            "--cutoff",
            "1",
            "--add_symbol",
            "<unk>:0",
            "--add_nonsplit_symbol",
            "<tag>:1",
        ],
    )
    assert tokens == ["<unk>", "<tag>", "a"]


def test_write_vocabulary_size_equal_to_added_symbols(tmp_path):
    tokens = _write_vocabulary(
        tmp_path,
        "a<tag>b",
        [
            "--token_type",
            "char",
            "--vocabulary_size",
            "2",
            "--add_symbol",
            "<unk>:0",
            "--add_nonsplit_symbol",
            "<tag>:1",
        ],
    )
    assert tokens == ["<unk>", "<tag>"]


@pytest.mark.parametrize(
    "args",
    [
        ["--add_symbol", "<unk>:0", "--add_symbol", "<unk>:1"],
        ["--add_symbol", "<unk>:0", "--add_nonsplit_symbol", "<unk>:1"],
    ],
)
def test_write_vocabulary_duplicate_added_symbol(tmp_path, args):
    with pytest.raises(RuntimeError, match="more than once.*<unk>"):
        _write_vocabulary(tmp_path, "abc", ["--token_type", "char"] + args)


def test_write_vocabulary_empty_field(tmp_path, caplog):
    # The selected column is empty on every row: no tokens, no OOV rate
    with caplog.at_level(logging.INFO):
        tokens = _write_vocabulary(
            tmp_path,
            "utt1,,abc",
            [
                "--delimiter",
                ",",
                "--field",
                "2",
                "--token_type",
                "char",
                "--add_symbol",
                "<unk>:0",
            ],
        )
    assert tokens == ["<unk>"]
    assert "OOV rate is not computed" in caplog.text


@pytest.mark.parametrize(
    "args, expected",
    [
        # asr.sh
        (
            ["--add_symbol", "<blank>:0", "--add_symbol", "<unk>:1"]
            + ["--add_symbol", "<sos/eos>:-1"],
            ["<blank>", "<unk>", "a", "b", "<sos/eos>"],
        ),
        # asr.sh with SOT
        (
            ["--add_symbol", "<blank>:0", "--add_symbol", "<unk>:1"]
            + ["--add_symbol", "<sos/eos>:-1", "--add_nonsplit_symbol", "<sc>:2"],
            ["<blank>", "<unk>", "<sc>", "a", "b", "<sos/eos>"],
        ),
        # s2t.sh
        (
            ["--add_symbol", "<blank>:0", "--add_symbol", "<unk>:1"]
            + ["--add_symbol", "<na>:-1", "--add_symbol", "<eos>:-2"]
            + ["--add_symbol", "<sos>:-3"],
            ["<blank>", "<unk>", "a", "b", "<sos>", "<eos>", "<na>"],
        ),
        # <unk>:-1
        (["--add_symbol", "<unk>:-1"], ["a", "b", "<unk>"]),
    ],
)
def test_write_vocabulary_egs2_symbol_patterns(tmp_path, args, expected):
    # The <sc> in the text is kept as one token only in the SOT pattern
    text = "ab<sc>ba" if "<sc>:2" in args else "abba"
    tokens = _write_vocabulary(tmp_path, text, ["--token_type", "char"] + args)
    assert tokens == expected


@pytest.mark.parametrize(
    "args, expected",
    [
        (
            ["--add_symbol", "<x>:-2", "--add_symbol", "<y>:-1"],
            ["a", "b", "c", "d", "<x>", "<y>"],
        ),
        (
            ["--add_symbol", "<unk>:1", "--add_symbol", "<blank>:0"],
            ["<blank>", "<unk>", "a", "b", "c", "d"],
        ),
        (
            ["--add_symbol", "<sos/eos>:-1", "--add_nonsplit_symbol", "<sc>:-1"],
            None,
        ),
    ],
)
def test_write_vocabulary_index_is_final_position(tmp_path, args, expected):
    if expected is None:
        with pytest.raises(RuntimeError, match="both placed at position"):
            _write_vocabulary(tmp_path, "abcd", ["--token_type", "char"] + args)
        return
    tokens = _write_vocabulary(tmp_path, "abcd", ["--token_type", "char"] + args)
    assert tokens == expected


def test_write_vocabulary_nonsplit_symbol_before_last_symbol(tmp_path):
    # <sos/eos> stays last when a nonsplit symbol is placed before it
    tokens = _write_vocabulary(
        tmp_path,
        "ab",
        [
            "--token_type",
            "char",
            "--add_symbol",
            "<sos/eos>:-1",
            "--add_nonsplit_symbol",
            "<sc>:-2",
        ],
    )
    assert tokens == ["a", "b", "<sc>", "<sos/eos>"]


@pytest.mark.parametrize("symbol", ["<x>:100", "<x>:-100", "<x>:3", "<x>:-4"])
def test_write_vocabulary_index_out_of_range(tmp_path, symbol):
    # "ab" plus one added symbol gives a list of three tokens
    with pytest.raises(RuntimeError, match="out of range"):
        _write_vocabulary(
            tmp_path, "ab", ["--token_type", "char", "--add_symbol", symbol]
        )


def test_write_vocabulary_error_keeps_existing_output(tmp_path):
    input_path = tmp_path / "text"
    output_path = tmp_path / "tokens"
    input_path.write_text("ab\n", encoding="utf-8")
    output_path.write_text("old\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="out of range"):
        main(
            [
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--write_vocabulary",
                "true",
                "--token_type",
                "char",
                "--add_symbol",
                "<x>:3",
            ]
        )
    assert output_path.read_text(encoding="utf-8") == "old\n"


@pytest.mark.parametrize("symbol", [":1", " :1"])
def test_write_vocabulary_empty_symbol_name(tmp_path, symbol):
    with pytest.raises(RuntimeError, match="Empty symbol name"):
        _write_vocabulary(
            tmp_path, "ab", ["--token_type", "char", "--add_symbol", symbol]
        )


@pytest.mark.parametrize("symbol", ["<x>", "<x>:a", "<x>:"])
def test_write_vocabulary_symbol_without_index(tmp_path, symbol):
    with pytest.raises(RuntimeError, match="Format error"):
        _write_vocabulary(
            tmp_path, "ab", ["--token_type", "char", "--add_symbol", symbol]
        )


def test_write_vocabulary_symbol_with_colon(tmp_path):
    tokens = _write_vocabulary(
        tmp_path,
        "a<a:b>b",
        ["--token_type", "char", "--add_nonsplit_symbol", "<a:b>:0"],
    )
    assert tokens == ["<a:b>", "a", "b"]


def test_write_vocabulary_nonsplit_symbol_name_is_stripped(tmp_path):
    tokens = _write_vocabulary(
        tmp_path,
        "a<tag>b",
        ["--token_type", "char", "--add_nonsplit_symbol", " <tag> :0"],
    )
    assert tokens == ["<tag>", "a", "b"]
