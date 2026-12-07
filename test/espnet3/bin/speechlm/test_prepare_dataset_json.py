"""Tests for `espnet3.bin.speechlm.prepare_dataset_json`."""

import json

import pytest

from espnet3.bin.speechlm.prepare_dataset_json import (
    main,
    prepare_dataset_json,
    validate_triplet,
)


def test_validate_triplet_and_error_cases(tmp_path):
    txt = tmp_path / "text.txt"
    txt.write_text("u1 hello world\n", encoding="utf-8")

    name, abs_path, reader = validate_triplet(f"text1,{txt},text")
    assert name == "text1"
    assert abs_path == str(txt.resolve())
    assert reader == "text"

    with pytest.raises(ValueError, match="Invalid triplet format"):
        validate_triplet("only,two")
    with pytest.raises(ValueError, match="Invalid entry name"):
        validate_triplet(f"bogus,{txt},text")
    with pytest.raises(ValueError, match="Path does not exist"):
        validate_triplet(f"text1,{tmp_path / 'missing.txt'},text")
    with pytest.raises(ValueError, match="Invalid reader"):
        validate_triplet(f"text1,{txt},unknown_reader")


def test_prepare_dataset_json_intersects_ids_and_rejects_duplicates(tmp_path):
    t1 = tmp_path / "t1.txt"
    t2 = tmp_path / "t2.txt"
    t1.write_text("u1 one\nu2 two\nu3 three\n", encoding="utf-8")
    t2.write_text("u2 two\nu3 three\nu4 four\n", encoding="utf-8")

    out = tmp_path / "merged.json"
    prepare_dataset_json(
        [f"text1,{t1},text", f"text2,{t2},text"],
        str(out),
        log_level="WARNING",
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["samples"] == ["u2", "u3"]
    assert [e["name"] for e in payload["data_entry"]] == ["text1", "text2"]

    with pytest.raises(ValueError, match="Duplicate data entry name"):
        prepare_dataset_json(
            [f"text1,{t1},text", f"text1,{t2},text"],
            str(tmp_path / "dup.json"),
            log_level="WARNING",
        )

    cli_out = tmp_path / "cli.json"
    assert (
        main(
            [
                "--triplets",
                f"text1,{t1},text",
                "--output-json",
                str(cli_out),
                "--log-level",
                "WARNING",
            ]
        )
        == 0
    )
    assert json.loads(cli_out.read_text(encoding="utf-8"))["samples"] == [
        "u1",
        "u2",
        "u3",
    ]
