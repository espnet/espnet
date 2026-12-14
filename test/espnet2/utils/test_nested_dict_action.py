import argparse
from argparse import Namespace

import pytest

from espnet2.utils.nested_dict_action import NestedDictAction


def test_NestedDictAction():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", action=NestedDictAction, default=3)

    assert parser.parse_args(["--conf", "a=3", "--conf", "c=4"]) == Namespace(
        conf={"a": 3, "c": 4}
    )
    assert parser.parse_args(["--conf", "c.d=4"]) == Namespace(conf={"c": {"d": 4}})
    assert parser.parse_args(["--conf", "c.d=4", "--conf", "c=2"]) == Namespace(
        conf={"c": 2}
    )
    assert parser.parse_args(["--conf", "{d: 5, e: 9}"]) == Namespace(
        conf={"d": 5, "e": 9}
    )
    assert parser.parse_args(["--conf", '{"d": 5, "e": 9}']) == Namespace(
        conf={"d": 5, "e": 9}
    )
    assert parser.parse_args(
        ["--conf", '{"d": 5, "e": 9}', "--conf", "d.e=3"]
    ) == Namespace(conf={"d": {"e": 3}, "e": 9})


def test_NestedDictAction_exception():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", action=NestedDictAction, default={"a": 4})
    with pytest.raises(SystemExit):
        parser.parse_args(["--aa", "{d: 5, e: 9}"])

    with pytest.raises(SystemExit):
        parser.parse_args(["--conf", "aaa"])

    with pytest.raises(SystemExit):
        parser.parse_args(["--conf", "[0, 1, 2]"])

    with pytest.raises(SystemExit):
        parser.parse_args(["--conf", "[cd, e, aaa]"])


def test_NestedDictAction_does_not_execute_code(tmp_path):
    """The value is parsed, never executed.

    This action reads values from the command line and, through
    configargparse, from a ``--config`` file, so an expression arriving here
    must not run. ``ast.literal_eval`` rejects it; the old ``eval`` ran it.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", action=NestedDictAction, default={})
    marker = tmp_path / "pwned"
    payload = f"__import__('pathlib').Path({str(marker)!r}).touch()"

    # Not a dict by either parser, so argparse still rejects the value ...
    with pytest.raises(SystemExit):
        parser.parse_args(["--conf", payload])

    # ... and, the point of this test, nothing ran on the way there.
    assert not marker.exists()


def test_NestedDictAction_dict_with_equals_in_value():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", action=NestedDictAction, default={})

    assert parser.parse_args(
        ["--conf", "{'stats_file': 'exp/lr=1e-3/feats_stats.npz'}"]
    ) == Namespace(conf={"stats_file": "exp/lr=1e-3/feats_stats.npz"})
    assert parser.parse_args(
        ["--conf", '{"url": "https://example.com?a=1"}']
    ) == Namespace(conf={"url": "https://example.com?a=1"})
    assert parser.parse_args(["--conf", "{tag: 'k=v', n: 2}"]) == Namespace(
        conf={"tag": "k=v", "n": 2}
    )
    assert parser.parse_args(
        ["--conf", "stats_file: exp/lr=1e-3/feats_stats.npz"]
    ) == Namespace(conf={"stats_file": "exp/lr=1e-3/feats_stats.npz"})
    assert parser.parse_args(["--conf", "a: x=1\nb: 2"]) == Namespace(
        conf={"a": "x=1", "b": 2}
    )

    with pytest.raises(SystemExit):
        parser.parse_args(["--conf", "{unclosed=1"])

    assert parser.parse_args(["--conf", "a.b={c: true}"]) == Namespace(
        conf={"a": {"b": {"c": True}}}
    )
    assert parser.parse_args(["--conf", "a=b: 1"]) == Namespace(conf={"a": {"b": 1}})
    assert parser.parse_args(["--conf", "a:b=1"]) == Namespace(conf={"a:b": 1})
    assert parser.parse_args(["--conf", "a=x=y"]) == Namespace(conf={"a": "x=y"})


def test_NestedDictAction_does_not_mutate_default_dict():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", action=NestedDictAction, default={"a": 4})

    assert parser.parse_args(["--conf", "{d: 5, e: 9}"]) == Namespace(
        conf={"a": 4, "d": 5, "e": 9}
    )
    assert parser.parse_args([]) == Namespace(conf={"a": 4})
    assert parser.parse_args(["--conf", '{"b": 2}']) == Namespace(conf={"a": 4, "b": 2})
