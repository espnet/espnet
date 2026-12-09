import argparse
import sys

import pytest
import yaml

from espnet2.utils import config_argparse


@pytest.fixture()
def parser():
    _parser = config_argparse.ArgumentParser("test")
    _parser.add_argument("--foo")
    _parser.add_argument("--bar")
    _parser.add_argument("--baz", action="store_true")
    _parser.add_argument("--count", action="count")
    return _parser


def test_config_argparse(tmpdir, parser):
    config = tmpdir / "a.yaml"
    with config.open("w") as f:
        yaml.safe_dump({"foo": "2", "baz": True, "count": 3}, f)

    args = parser.parse_args(["--config", str(config), "--bar", "4"])
    assert args.foo == "2"
    assert args.bar == "4"
    assert args.baz
    assert args.count == 3


def test_config_argparse_config_not_found(parser):
    with pytest.raises(SystemExit):
        parser.parse_args(["--config", "dummy.yaml", "--bar", "4"])


def test_config_argparse_not_dict(tmpdir, parser):
    config = tmpdir / "a.yaml"
    with config.open("w") as f:
        yaml.safe_dump([1, 2, 3], f)

    with pytest.raises(SystemExit):
        parser.parse_args(["--config", str(config), "--bar", "4"])


def test_config_argparse_invalid_key(tmpdir, parser):
    config = tmpdir / "a.yaml"
    with config.open("w") as f:
        yaml.safe_dump({"foo": "2", "dummy": "aaa"}, f)

    with pytest.raises(SystemExit):
        parser.parse_args(["--config", str(config), "--bar", "4"])


def test_config_argparse_not_dict_formats_path(tmpdir, parser, capsys):
    config = tmpdir / "a.yaml"
    with config.open("w") as f:
        yaml.safe_dump([1, 2, 3], f)

    with pytest.raises(SystemExit):
        parser.parse_args(["--config", str(config)])

    err = capsys.readouterr().err
    assert str(config) in err
    assert "{_args.config}" not in err


def test_config_argparse_does_not_leak_defaults_across_calls(tmpdir, parser):
    config_a = tmpdir / "a.yaml"
    with config_a.open("w") as f:
        yaml.safe_dump({"foo": "from_a", "baz": True}, f)

    config_b = tmpdir / "b.yaml"
    with config_b.open("w") as f:
        yaml.safe_dump({"bar": "from_b"}, f)

    args_a = parser.parse_args(["--config", str(config_a)])
    assert args_a.foo == "from_a"
    assert args_a.baz is True

    args_plain = parser.parse_args([])
    assert args_plain.foo is None
    assert args_plain.baz is False

    args_b = parser.parse_args(["--config", str(config_b)])
    assert args_b.foo is None
    assert args_b.bar == "from_b"
    assert args_b.baz is False


def test_config_argparse_explicit_namespace_not_double_parsed(tmpdir):
    p = config_argparse.ArgumentParser("test")
    p.add_argument("--count", action="count", default=0)
    p.add_argument("--item", action="append")

    ns_no_cfg = argparse.Namespace()
    args, _ = p.parse_known_args(["--count", "--item", "x"], namespace=ns_no_cfg)
    assert args is ns_no_cfg
    assert args.count == 1
    assert args.item == ["x"]

    config = tmpdir / "a.yaml"
    with config.open("w") as f:
        yaml.safe_dump({"count": 3}, f)

    ns_with_cfg = argparse.Namespace()
    args_cfg, _ = p.parse_known_args(
        ["--config", str(config), "--count", "--item", "y"],
        namespace=ns_with_cfg,
    )
    assert args_cfg is ns_with_cfg
    assert args_cfg.count == 4
    assert args_cfg.item == ["y"]

    ns_preset = argparse.Namespace(config=str(config))
    args_preset, _ = p.parse_known_args(
        ["--count", "--item", "z"],
        namespace=ns_preset,
    )
    assert args_preset is ns_preset
    assert args_preset.count == 4
    assert args_preset.item == ["z"]


def test_config_argparse_single_pass_type_converter_without_config():
    calls = []

    def convert(val):
        calls.append(val)
        return int(val)

    p = config_argparse.ArgumentParser("test")
    p.add_argument("--num", type=convert)
    args, unknown = p.parse_known_args(["--num", "7", "--extra"])
    assert args.num == 7
    assert unknown == ["--extra"]
    assert calls == ["7"]


def test_config_argparse_accepts_iterator_args(tmpdir, parser):
    config = tmpdir / "a.yaml"
    with config.open("w") as f:
        yaml.safe_dump({"foo": "2"}, f)

    args = parser.parse_args(iter(["--config", str(config), "--bar", "4"]))
    assert args.foo == "2"
    assert args.bar == "4"


def test_config_argparse_defaults_to_sys_argv(tmpdir, parser, monkeypatch):
    config = tmpdir / "a.yaml"
    with config.open("w") as f:
        yaml.safe_dump({"foo": "2"}, f)

    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(config), "--bar", "4"])
    args = parser.parse_args()
    assert args.foo == "2"
    assert args.bar == "4"


def test_config_argparse_preserves_argument_group_defaults(tmpdir):
    p = config_argparse.ArgumentParser("test")
    group = p.add_argument_group("grp")

    config = tmpdir / "empty.yaml"
    with config.open("w") as f:
        yaml.safe_dump({}, f)

    p.parse_args(["--config", str(config)])
    group.set_defaults(marker="ok")
    assert p.parse_args([]).marker == "ok"


def test_config_argparse_probe_preserves_existing_namespace_attrs(tmpdir):
    p = config_argparse.ArgumentParser("test")
    p.add_argument("--num", type=int, default="bad")
    p.add_argument("--item", action="append")

    ns = argparse.Namespace(num=42, item=["init"])
    args, _ = p.parse_known_args(["--item", "cli"], namespace=ns)
    assert args is ns
    assert args.num == 42
    assert args.item == ["init", "cli"]

    config = tmpdir / "a.yaml"
    with config.open("w") as f:
        yaml.safe_dump({}, f)

    ns_cfg = argparse.Namespace(num=42, item=["init"])
    args_cfg, _ = p.parse_known_args(
        ["--config", str(config), "--item", "cli"], namespace=ns_cfg
    )
    assert args_cfg is ns_cfg
    assert args_cfg.num == 42
    assert args_cfg.item == ["init", "cli"]


@pytest.mark.parametrize("with_config", [False, True])
def test_config_argparse_probe_preserves_custom_action_context(tmp_path, with_config):
    class WithPrefix(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            setattr(namespace, self.dest, namespace.prefix + values)

    p = config_argparse.ArgumentParser("test")
    p.add_argument("--name", action=WithPrefix)
    namespace = argparse.Namespace(prefix="id:")
    cli_args = ["--name", "alice"]
    if with_config:
        config = tmp_path / "a.yaml"
        config.write_text("{}", encoding="utf-8")
        cli_args.extend(["--config", str(config)])

    args = p.parse_args(cli_args, namespace=namespace)

    assert args is namespace
    assert args.name == "id:alice"


@pytest.mark.parametrize("with_config", [False, True])
def test_config_argparse_probe_preserves_read_only_property(tmp_path, with_config):
    class NamespaceWithHistory(argparse.Namespace):
        @property
        def history(self):
            return self._history

    class Record(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            namespace.history.append(values)
            setattr(namespace, self.dest, values)

    p = config_argparse.ArgumentParser("test")
    p.add_argument("--history")
    p.add_argument("--record", action=Record)
    namespace = NamespaceWithHistory(_history=[])
    cli_args = ["--record", "cli"]
    if with_config:
        config = tmp_path / "a.yaml"
        config.write_text("{}", encoding="utf-8")
        cli_args.extend(["--config", str(config)])

    args = p.parse_args(cli_args, namespace=namespace)

    assert args is namespace
    assert args.history == ["cli"]
