"""Unit tests for the WAXAL Lusoga recipe's source handling (dataset/builder.py).

They cover where the pinned files are looked for, the sha256 pin, and both
download paths: without a data-provenance tool (download, then verify the
sha256) and with one (the tool must cover every URL first). Downloads are
replaced by a stub that writes given bytes, so no network or corpus is needed.
"""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from egs3.waxal_lusoga.esp2_asr.dataset import builder

GOOD = b"id,v2_split\nsog_1,train\n"


@pytest.fixture
def pinned_split_map(monkeypatch):
    """Pin the split map to the sha256 of ``GOOD`` for the duration of a test."""
    monkeypatch.setitem(
        builder.PINNED_SHA256, builder.SPLIT_MAP, hashlib.sha256(GOOD).hexdigest()
    )
    return builder.SPLIT_MAP


@pytest.fixture
def fake_download(monkeypatch):
    """Replace the downloader by a stub that writes ``stub.payload``.

    Returns the stub; ``stub.calls`` lists the requested URLs.
    """
    stub = SimpleNamespace(calls=[], payload=GOOD)

    def download_url(url, dst_path, logger=None):
        stub.calls.append(url)
        Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
        Path(dst_path).write_bytes(stub.payload)

    monkeypatch.setattr(builder, "download_url", download_url)
    return stub


@pytest.fixture
def no_tool(monkeypatch):
    """Run as a third party would: no provenance tool configured."""
    monkeypatch.delenv("PROVENANCE_CHECK", raising=False)
    monkeypatch.delenv("PROVENANCE_DIR", raising=False)


def make_tool(tmp_path, monkeypatch, exit_code):
    """Configure a stub provenance tool that exits with ``exit_code``.

    The stub records its arguments in ``args.txt`` next to it.
    """
    script = tmp_path / "provenance_check.py"
    script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "Path(__file__).with_name('args.txt').write_text('\\n'.join(sys.argv[1:]))\n"
        f"print('stub covers')\nsys.exit({exit_code})\n"
    )
    sheets = tmp_path / "sheets"
    sheets.mkdir()
    monkeypatch.setenv("PROVENANCE_CHECK", str(script))
    monkeypatch.setenv("PROVENANCE_DIR", str(sheets))
    return script.with_name("args.txt"), sheets


def test_source_root_priority(tmp_path, monkeypatch):
    monkeypatch.delenv("WAXAL_LUSOGA", raising=False)
    assert builder.resolve_source_root(tmp_path) == (tmp_path / "download").resolve()
    monkeypatch.setenv("WAXAL_LUSOGA", str(tmp_path / "env"))
    assert builder.resolve_source_root(tmp_path) == (tmp_path / "env").resolve()
    assert (
        builder.resolve_source_root(tmp_path, tmp_path / "arg")
        == (tmp_path / "arg").resolve()
    )


def test_eight_files_are_pinned_by_sha256_at_the_revision():
    assert len(builder.PINNED_FILES) == 8
    assert builder.SPLIT_MAP in builder.PINNED_FILES
    assert len(builder.PARQUET_FILES) == 7
    assert all(len(h) == 64 for h in builder.PINNED_SHA256.values())
    assert set(builder.PINNED_SIZE) == set(builder.PINNED_SHA256)
    assert all(size > 0 for size in builder.PINNED_SIZE.values())
    urls = [builder.build_file_url(rel) for rel in builder.PINNED_FILES]
    assert all(f"/resolve/{builder.REVISION}/" in url for url in urls)


def test_get_file_problem_checks_sha256(tmp_path, pinned_split_map):
    assert builder.get_file_problem(tmp_path, pinned_split_map) == "missing"
    path = tmp_path / pinned_split_map
    path.parent.mkdir(parents=True)
    path.write_bytes(GOOD)
    assert builder.get_file_problem(tmp_path, pinned_split_map) is None
    path.write_bytes(GOOD + b"sog_2,test\n")
    assert builder.get_file_problem(tmp_path, pinned_split_map).startswith("sha256 ")


# ------------------------------------------------- without a provenance tool


def test_no_tool_means_no_check(no_tool):
    assert (
        builder.check_provenance([builder.build_file_url(builder.SPLIT_MAP)]) is False
    )


def test_no_tool_downloads_and_verifies(
    tmp_path, no_tool, pinned_split_map, fake_download
):
    builder.download_pinned(tmp_path, [pinned_split_map])
    assert fake_download.calls == [builder.build_file_url(pinned_split_map)]
    assert (tmp_path / pinned_split_map).read_bytes() == GOOD
    assert builder.get_file_problem(tmp_path, pinned_split_map) is None


def test_no_tool_rejects_a_wrong_download(
    tmp_path, no_tool, pinned_split_map, fake_download
):
    fake_download.payload = b"not the pinned file"
    with pytest.raises(RuntimeError, match="does not match the pin"):
        builder.download_pinned(tmp_path, [pinned_split_map])
    # The wrong bytes never take the file's name, so a rerun downloads again.
    assert not (tmp_path / pinned_split_map).exists()


def test_only_pinned_files_can_be_downloaded(tmp_path, no_tool, fake_download):
    with pytest.raises(ValueError, match="Not pinned"):
        builder.download_pinned(tmp_path, ["data/ASR/sog/sog-unlabeled-00000.parquet"])
    assert fake_download.calls == []


# ---------------------------------------------------- with a provenance tool


def test_tool_must_cover_before_download(
    tmp_path, monkeypatch, pinned_split_map, fake_download
):
    args_file, sheets = make_tool(tmp_path, monkeypatch, exit_code=0)
    root = tmp_path / "corpus"
    builder.download_pinned(root, [pinned_split_map])
    url = builder.build_file_url(pinned_split_map)
    assert args_file.read_text().split("\n") == ["covers", url, "--dir", str(sheets)]
    assert fake_download.calls == [url]
    assert builder.get_file_problem(root, pinned_split_map) is None


def test_tool_refusal_blocks_download(
    tmp_path, monkeypatch, pinned_split_map, fake_download
):
    make_tool(tmp_path, monkeypatch, exit_code=1)
    with pytest.raises(RuntimeError, match="do not cover every file"):
        builder.download_pinned(tmp_path / "corpus", [pinned_split_map])
    assert fake_download.calls == []


def test_tool_set_without_sheet_dir_is_refused(tmp_path, monkeypatch, fake_download):
    make_tool(tmp_path, monkeypatch, exit_code=0)
    monkeypatch.delenv("PROVENANCE_DIR")
    with pytest.raises(RuntimeError, match="PROVENANCE_DIR must name"):
        builder.check_provenance([builder.build_file_url(builder.SPLIT_MAP)])


def test_tool_set_to_a_missing_script_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("PROVENANCE_CHECK", str(tmp_path / "absent.py"))
    with pytest.raises(RuntimeError, match="is not a file"):
        builder.check_provenance([builder.build_file_url(builder.SPLIT_MAP)])


def test_escape_keeps_one_clip_per_line():
    assert builder.escape("a\tb\nc\\d\r") == "a\\tb\\nc\\\\d\\r"


@pytest.mark.parametrize(
    "text",
    ["", "plain", "two\nlines", "tab\there", "cr\r\nlf", "back\\slash", "\\n literal"],
)
def test_unescape_inverts_escape(text):
    assert builder.unescape(builder.escape(text)) == text


def test_normalize_of_unescaped_raw_text_matches_norm_text(tmp_path):
    """A manifest row read back gives the norm_text written next to it."""
    records = [
        dict(
            id="sog_2",
            speaker_id="7",
            duration_s=12.0,
            parquet_file="data/ASR/sog/x.parquet",
            row_index=0,
            audio_sha256="0" * 64,
            raw_text="Omusaadha\nali  mu Kibuga.",
        )
    ]
    records[0]["norm_text"] = builder.normalize(records[0]["raw_text"])
    path = tmp_path / "m.tsv"
    builder.write_manifest(path, records)
    header, row = path.read_text(encoding="utf-8").splitlines()
    fields = dict(zip(header.split("\t"), row.split("\t")))
    assert "\n" not in fields["raw_text"]
    assert (
        builder.normalize(builder.unescape(fields["raw_text"])) == fields["norm_text"]
    )


def test_unescape_rejects_an_unknown_escape():
    with pytest.raises(ValueError, match="Invalid escape"):
        builder.unescape("bad\\x")
