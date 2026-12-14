from pathlib import Path

from espnet2.fileio.vad_scp import VADScpReader, VADScpWriter


def test_VADScpReader(tmp_path: Path):
    p = tmp_path / "vad.scp"
    with p.open("w") as f:
        f.write("abc 0.0000:1.2000\n")
        f.write("def 3.0000:4.5000 7.0000:9.0000\n")

    desired = {"abc": [(0.0, 1.2)], "def": [(3.0, 4.5), (7.0, 9.0)]}
    target = VADScpReader(p)

    for k in desired:
        assert target[k] == desired[k]
    assert len(target) == len(desired)
    assert tuple(target.keys()) == tuple(desired)
    assert "zzz" not in target


def test_VADScpWriter(tmp_path: Path):
    p = tmp_path / "vad.scp"
    with VADScpWriter(p) as writer:
        writer["abc"] = [(0.0, 1.2)]
        writer["def"] = [(3.0, 4.5), (7.0, 9.0)]

    assert p.read_text() == "abc 0.0000:1.2000\ndef 3.0000:4.5000 7.0000:9.0000\n"
    target = VADScpReader(p)
    assert target["abc"] == [(0.0, 1.2)]
    assert target["def"] == [(3.0, 4.5), (7.0, 9.0)]


def test_VADScpReader_empty_and_whitespace(tmp_path: Path):
    p = tmp_path / "vad.scp"
    with p.open("w") as f:
        f.write("empty_bare\n")
        f.write("empty_space \n")
        f.write("multi_ws 1.0000:2.5000  3.0000:4.5000\t5.0000:6.0000\n")

    reader = VADScpReader(p)
    assert reader["empty_bare"] == []
    assert reader["empty_space"] == []
    assert reader["multi_ws"] == [(1.0, 2.5), (3.0, 4.5), (5.0, 6.0)]


def test_VADScpWriter_empty_roundtrip(tmp_path: Path):
    p = tmp_path / "vad.scp"
    with VADScpWriter(p) as writer:
        writer["silence"] = []
        writer["speech"] = [(0.5, 1.5)]

    reader = VADScpReader(p)
    assert reader["silence"] == []
    assert reader["speech"] == [(0.5, 1.5)]
