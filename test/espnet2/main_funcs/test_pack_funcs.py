import os
import stat
import tarfile
from io import BytesIO
from pathlib import Path

import pytest
import yaml

import espnet2.main_funcs.pack_funcs as pack_funcs
from espnet2.main_funcs.pack_funcs import (
    UNPACK_COMPLETE_KEY,
    Archiver,
    UnsafeArchiveMemberError,
    find_path_and_change_it_recursive,
    get_dict_from_cache,
    pack,
    unpack,
)

ARCHIVE_TYPES = ["tgz", "tar", "tbz2", "txz", "zip"]


def test_find_path_and_change_it_recursive():
    target = {"a": ["foo/path.npy"], "b": 3}
    target = find_path_and_change_it_recursive(target, "foo/path.npy", "bar/path.npy")
    assert target == {"a": ["bar/path.npy"], "b": 3}


@pytest.mark.parametrize(
    "type",
    ["tgz", "tar", "tbz2", "txz", "zip"],
)
def test_pack_unpack(tmp_path: Path, type):
    files = {"abc": str(tmp_path / "foo.pth")}
    with (tmp_path / "foo.pth").open("w"):
        pass
    with (tmp_path / "bar.yaml").open("w") as f:
        # I dared to stack "/" to test
        yaml.safe_dump({"a": str(tmp_path / "//foo.pth")}, f)
    with (tmp_path / "a").open("w"):
        pass
    (tmp_path / "b").mkdir(parents=True, exist_ok=True)
    with (tmp_path / "b" / "a").open("w"):
        pass

    pack(
        files=files,
        yaml_files={"def": str(tmp_path / "bar.yaml")},
        option=[tmp_path / "a", tmp_path / "b" / "a"],
        outpath=str(tmp_path / f"out.{type}"),
    )

    retval = unpack(str(tmp_path / f"out.{type}"), str(tmp_path))
    # Retry unpack. If cache file exists, generate dict from it
    retval2 = unpack(str(tmp_path / f"out.{type}"), str(tmp_path))
    assert retval == {
        "abc": str(tmp_path / tmp_path / "foo.pth"),
        "def": str(tmp_path / tmp_path / "bar.yaml"),
    }
    assert retval2 == {
        "abc": str(tmp_path / tmp_path / "foo.pth"),
        "def": str(tmp_path / tmp_path / "bar.yaml"),
    }


def _pack_relative(type):
    # A recipe packs its files by paths relative to the current directory
    Path("exp").mkdir()
    Path("exp/model.pth").write_bytes(b"model")
    with Path("exp/config.yaml").open("w") as f:
        yaml.safe_dump({"model_file": "exp/model.pth"}, f)
    pack(
        files={"model_file": "exp/model.pth"},
        yaml_files={"train_config": "exp/config.yaml"},
        outpath=f"out.{type}",
    )


@pytest.mark.parametrize(
    "type",
    ["tgz", "tar", "tbz2", "txz", "zip"],
)
def test_unpack_cache_with_relative_paths(tmp_path: Path, monkeypatch, type):
    monkeypatch.chdir(tmp_path)
    _pack_relative(type)

    retval = unpack(f"out.{type}", "cache")
    assert retval == {
        "model_file": str(Path("cache/exp/model.pth")),
        "train_config": str(Path("cache/exp/config.yaml")),
    }
    assert get_dict_from_cache("cache/meta.yaml") == retval

    # The second call returns the unpacked files without extracting again
    Path("cache/exp/model.pth").write_bytes(b"in use")
    assert unpack(f"out.{type}", "cache") == retval
    assert Path("cache/exp/model.pth").read_bytes() == b"in use"


def _write_nested(path):
    # meta.yaml is in a subdirectory of the archive, and its paths include it
    meta = {
        "files": {"model_file": "bundle/model.pth"},
        "yaml_files": {"train_config": "bundle/config.yaml"},
    }
    members = {
        "bundle/meta.yaml": yaml.safe_dump(meta).encode(),
        "bundle/config.yaml": yaml.safe_dump({"model": "bundle/model.pth"}).encode(),
        "bundle/model.pth": b"model",
    }
    with Archiver(path, mode="w") as archive:
        for name, data in members.items():
            archive.addfile(archive.generate_info(name, len(data)), BytesIO(data))


def _make_archive(type, layout):
    """Write out.<type> and return where unpack(..., "cache") puts its model."""
    if layout == "packed":
        _pack_relative(type)
        return Path("cache/exp/model.pth")
    _write_nested(f"out.{type}")
    return Path("cache/bundle/model.pth")


@pytest.mark.parametrize("layout", ["packed", "nested"])
@pytest.mark.parametrize("type", ARCHIVE_TYPES)
def test_unpack_reuses_warm_cache(tmp_path: Path, monkeypatch, type, layout):
    monkeypatch.chdir(tmp_path)
    model = _make_archive(type, layout)

    retval = unpack(f"out.{type}", "cache")
    assert retval["model_file"] == str(model)
    assert model.read_bytes() == b"model"

    # Later calls return the same paths from the cache and leave the model alone
    model.write_bytes(b"in use")
    assert unpack(f"out.{type}", "cache") == retval
    assert model.read_bytes() == b"in use"

    # A file at the path that repeats the directory of meta.yaml is not picked
    doubled = model.parent / model.relative_to("cache")
    doubled.parent.mkdir(parents=True, exist_ok=True)
    doubled.write_bytes(b"doubled")
    assert unpack(f"out.{type}", "cache") == retval
    assert model.read_bytes() == b"in use"


def _interrupt(monkeypatch, stage):
    """Make the next unpack() fail at ``stage``, as an interruption would."""
    if stage == "model":
        extract = Archiver.extract

        def partial_extract(self, info, path=None):
            name = self.get_name_from_info(info)
            if name.endswith("model.pth"):
                (Path(path) / name).write_bytes(b"mo")
                raise OSError("interrupted")
            return extract(self, info, path)

        monkeypatch.setattr(Archiver, "extract", partial_extract)
    elif stage == "meta_write":
        safe_dump = yaml.safe_dump

        def failing_dump(data, stream=None, **kwargs):
            if isinstance(data, dict) and UNPACK_COMPLETE_KEY in data:
                stream.write("files:")
                raise OSError("interrupted")
            return safe_dump(data, stream, **kwargs)

        monkeypatch.setattr(pack_funcs.yaml, "safe_dump", failing_dump)
    else:

        def failing_replace(src, dst):
            raise OSError("interrupted")

        monkeypatch.setattr(pack_funcs.os, "replace", failing_replace)


@pytest.mark.parametrize("start", ["fresh", "rebuild"])
@pytest.mark.parametrize("stage", ["model", "meta_write", "meta_publish"])
@pytest.mark.parametrize("type", ["tgz", "zip"])
def test_unpack_interrupted(tmp_path: Path, monkeypatch, type, stage, start):
    monkeypatch.chdir(tmp_path)
    model = _make_archive(type, "packed")
    if start == "rebuild":
        # A complete cache is extracted again over itself
        retval = unpack(f"out.{type}", "cache")

    with monkeypatch.context() as m:
        _interrupt(m, stage)
        with pytest.raises(OSError, match="interrupted"):
            unpack(f"out.{type}", "cache", use_cache=start == "fresh")
    # Neither a meta.yaml nor a temporary file of one is left
    assert sorted(p.name for p in Path("cache").glob("*meta.yaml*")) == []

    # The next call extracts the whole model again, and the one after reuses it
    retval = unpack(f"out.{type}", "cache")
    assert retval["model_file"] == str(model)
    assert model.read_bytes() == b"model"
    model.write_bytes(b"in use")
    assert unpack(f"out.{type}", "cache") == retval
    assert model.read_bytes() == b"in use"


def _make_legacy_cache(type):
    """Leave cache/ as an older version did when stopped while writing the model.

    It wrote meta.yaml first, as it is in the archive, without the completion key.
    """
    model = _make_archive(type, "packed")
    unpack(f"out.{type}", "cache")
    with Archiver(f"out.{type}") as archive:
        for info in archive:
            if archive.get_name_from_info(info) == "meta.yaml":
                archive.extract(info, path="cache")
    assert UNPACK_COMPLETE_KEY not in yaml.safe_load(
        Path("cache/meta.yaml").read_text()
    )
    model.write_bytes(b"mo")
    return model


@pytest.mark.parametrize("type", ["tgz", "zip"])
def test_unpack_repairs_legacy_cache(tmp_path: Path, monkeypatch, type):
    monkeypatch.chdir(tmp_path)
    model = _make_legacy_cache(type)
    # ModelDownloader looks the cache up this way before it calls unpack()
    assert get_dict_from_cache("cache/meta.yaml") is None

    retval = unpack(f"out.{type}", "cache")
    assert retval["model_file"] == str(model)
    assert model.read_bytes() == b"model"
    assert get_dict_from_cache("cache/meta.yaml") == retval
    model.write_bytes(b"in use")
    assert unpack(f"out.{type}", "cache") == retval
    assert model.read_bytes() == b"in use"


@pytest.mark.parametrize("value", [None, 3, ["exp/model.pth"]])
@pytest.mark.parametrize("field", ["files", "yaml_files"])
def test_unpack_repairs_cache_with_malformed_path(
    tmp_path: Path, monkeypatch, field, value
):
    monkeypatch.chdir(tmp_path)
    model = _make_archive("tgz", "packed")
    retval = unpack("out.tgz", "cache")

    # meta.yaml has the completion key, but a path in it is not a string
    meta = Path("cache/meta.yaml")
    d = yaml.safe_load(meta.read_text())
    assert d[UNPACK_COMPLETE_KEY] == 1
    key = next(iter(d[field]))
    d[field][key] = value
    meta.write_text(yaml.safe_dump(d))
    model.write_bytes(b"mo")
    assert get_dict_from_cache(meta) is None

    assert unpack("out.tgz", "cache") == retval
    assert model.read_bytes() == b"model"
    assert get_dict_from_cache(meta) == retval


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("umask", [0o022, 0o002])
@pytest.mark.parametrize("type", ["tgz", "zip"])
def test_unpack_publishes_meta_with_umask_mode(
    tmp_path: Path, monkeypatch, type, umask
):
    monkeypatch.chdir(tmp_path)
    model = _make_archive(type, "packed")
    old_umask = os.umask(umask)
    try:
        unpack(f"out.{type}", "cache")
    finally:
        os.umask(old_umask)

    # The mode extraction gives it, as the model: zipfile uses the umask, tarfile
    # the member's mode (0644 for the members pack() writes)
    mode = stat.S_IMODE(Path("cache/meta.yaml").stat().st_mode)
    assert mode == (0o666 & ~umask if type == "zip" else 0o644)
    assert mode == stat.S_IMODE(model.stat().st_mode)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("member_mode", [0o600, 0o640, 0o644])
def test_unpack_keeps_tar_meta_mode(tmp_path: Path, monkeypatch, member_mode):
    monkeypatch.chdir(tmp_path)
    meta = {"files": {"model_file": "model.pth"}, "yaml_files": {}}
    members = {"meta.yaml": yaml.safe_dump(meta).encode(), "model.pth": b"model"}
    with tarfile.open("out.tgz", "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = member_mode
            tf.addfile(info, BytesIO(data))

    safe_dump = yaml.safe_dump

    def dump_private_meta(data, stream):
        assert stat.S_IMODE(os.fstat(stream.fileno()).st_mode) == 0o600
        return safe_dump(data, stream)

    monkeypatch.setattr(yaml, "safe_dump", dump_private_meta)
    old_umask = os.umask(0o022)
    try:
        unpack("out.tgz", "cache")
    finally:
        os.umask(old_umask)

    # A meta.yaml kept private in the archive stays private, as the model does
    assert stat.S_IMODE(Path("cache/meta.yaml").stat().st_mode) == member_mode
    assert stat.S_IMODE(Path("cache/model.pth").stat().st_mode) == member_mode


@pytest.mark.parametrize("content", ["", "files:\n", "- a list\n"])
def test_get_dict_from_cache_rejects_unusable_meta(tmp_path: Path, content):
    (tmp_path / "meta.yaml").write_text(content)
    assert get_dict_from_cache(tmp_path / "meta.yaml") is None


@pytest.mark.parametrize("type", ["tgz", "zip"])
def test_model_downloader_reuses_and_repairs_local_archive(
    tmp_path: Path, monkeypatch, type
):
    downloader = pytest.importorskip("espnet_model_zoo.downloader")
    monkeypatch.chdir(tmp_path)
    _make_archive(type, "packed")
    zoo = downloader.ModelDownloader(cachedir=str(tmp_path / "zoo"))

    retval = zoo.download_and_unpack(str(tmp_path / f"out.{type}"))
    model = Path(retval["model_file"])
    assert model.read_bytes() == b"model"
    model.write_bytes(b"in use")
    assert zoo.download_and_unpack(str(tmp_path / f"out.{type}")) == retval
    assert model.read_bytes() == b"in use"

    # A cache left by an older version, with a truncated model, is extracted again
    meta = model.parents[1] / "meta.yaml"
    d = yaml.safe_load(meta.read_text())
    del d[UNPACK_COMPLETE_KEY]
    meta.write_text(yaml.safe_dump(d))
    model.write_bytes(b"mo")
    assert zoo.download_and_unpack(str(tmp_path / f"out.{type}")) == retval
    assert model.read_bytes() == b"model"


def test_pack_not_exist_file():
    with pytest.raises(FileNotFoundError):
        pack(files={"a": "aaa"}, yaml_files={}, outpath="out")


def test_unpack_no_meta_yaml(tmp_path: Path):
    with tarfile.open(tmp_path / "a.tgz", "w:gz"):
        pass
    with pytest.raises(RuntimeError):
        unpack(str(tmp_path / "a.tgz"), "out")


@pytest.mark.parametrize(
    "type",
    ["tgz", "tar", "tbz2", "txz", "zip"],
)
def test_pack_unpack_recursive(tmp_path: Path, type):
    p = tmp_path / "a" / "b"
    p.mkdir(parents=True)
    with (p / "foo.pth").open("w"):
        pass

    pack(
        files={},
        yaml_files={},
        option=[p],
        outpath=str(tmp_path / f"out.{type}"),
    )

    unpack(str(tmp_path / f"out.{type}"), str(tmp_path))
    assert (tmp_path / p / "foo.pth").exists()


def _tar_with_members(path: Path, members):
    """Write a tar whose meta.yaml declares `yaml_files` / `files` as given."""
    import io

    with tarfile.open(path, "w") as tf:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


@pytest.mark.parametrize("member", ["../escaped.pth", "a/../../escaped.pth"])
def test_unpack_refuses_tar_slip_member(tmp_path: Path, member):
    """A tar member whose name escapes outpath must not be written."""
    meta = yaml.safe_dump({"yaml_files": {}, "files": {}}).encode()
    _tar_with_members(
        tmp_path / "evil.tar",
        [("meta.yaml", meta), (member, b"PWNED")],
    )
    outpath = tmp_path / "deep" / "out"
    outpath.mkdir(parents=True)

    with pytest.raises(UnsafeArchiveMemberError):
        unpack(str(tmp_path / "evil.tar"), str(outpath))
    assert not (tmp_path / "deep" / "escaped.pth").exists()
    assert not (tmp_path / "escaped.pth").exists()


def test_unpack_refuses_traversal_in_yaml_rewrite_branch(tmp_path: Path):
    """The yaml-rewrite branch joins paths by hand, bypassing tarfile."""
    meta = yaml.safe_dump(
        {"yaml_files": {"cfg": "../escaped.yaml"}, "files": {}}
    ).encode()
    _tar_with_members(
        tmp_path / "evil.tar",
        [
            ("meta.yaml", meta),
            ("../escaped.yaml", yaml.safe_dump({"a": 1}).encode()),
        ],
    )
    outpath = tmp_path / "deep" / "out"
    outpath.mkdir(parents=True)

    with pytest.raises(UnsafeArchiveMemberError):
        unpack(str(tmp_path / "evil.tar"), str(outpath))
    assert not (tmp_path / "deep" / "escaped.yaml").exists()


def test_unpack_refuses_absolute_member(tmp_path: Path):
    """An absolute member name replaces outpath under pathlib semantics."""
    escaped = tmp_path / "absolute_escape.pth"
    meta = yaml.safe_dump({"yaml_files": {}, "files": {}}).encode()
    with tarfile.open(tmp_path / "evil.tar", "w") as tf:
        import io

        info = tarfile.TarInfo("meta.yaml")
        info.size = len(meta)
        tf.addfile(info, io.BytesIO(meta))
        # tarfile.add() strips leading "/", so set the name on TarInfo directly.
        info2 = tarfile.TarInfo(str(escaped))
        info2.size = 5
        tf.addfile(info2, io.BytesIO(b"PWNED"))

    outpath = tmp_path / "out"
    outpath.mkdir()
    with pytest.raises(UnsafeArchiveMemberError):
        unpack(str(tmp_path / "evil.tar"), str(outpath))
    assert not escaped.exists()
