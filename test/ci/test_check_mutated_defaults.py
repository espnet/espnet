"""ci/check_mutated_defaults.py on small sources.

The check is only useful if it flags every way a function writes into its
own default and stays quiet on defaults that are copied or only read, so
both sides are pinned here.
"""

import importlib.util
import textwrap
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[2] / "ci" / "check_mutated_defaults.py"
_spec = importlib.util.spec_from_file_location("check_mutated_defaults", _SCRIPT)
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)


def _errors(source):
    return checker.check_source(textwrap.dedent(source), "x.py")


@pytest.mark.parametrize(
    "body",
    [
        "params.update(a=1)",
        "params.setdefault('a', 1)",
        "params.pop('a')",
        "params['a'] = 1",
        "params['a']['b'] = 1",
        "params['a'].update(b=1)",
        "del params['a']",
        "params['a'] += 1",
        "params |= {'a': 1}",
        "first, params['a'] = 0, 1",
        "[params.update(a=i) for i in range(2)]",
    ],
)
def test_flags_modified_dict_default(body):
    source = f"""
    def f(x, params={{"a": {{}}}}):
        {body}
    """
    errors = _errors(source)
    assert len(errors) == 1
    assert "f() modifies its default argument 'params'" in errors[0]
    assert errors[0].startswith("x.py:3:")


@pytest.mark.parametrize("default", ["[]", "[1, 2]", "list()", "set()"])
def test_flags_modified_list_and_set_defaults(default):
    method = "add" if "set" in default else "append"
    errors = _errors(f"""
    def f(items={default}):
        items.{method}(3)
    """)
    assert len(errors) == 1


def test_flags_keyword_only_default_and_method():
    errors = _errors("""
    class Model:
        def __init__(self, *, conf={"a": 1}):
            conf.update(b=2)
    """)
    assert len(errors) == 1
    assert "__init__() modifies its default argument 'conf'" in errors[0]


def test_flags_copy_made_after_the_modification():
    errors = _errors("""
    import copy

    def f(params={}):
        params.update(a=1)
        params = copy.deepcopy(params)
    """)
    assert len(errors) == 1


@pytest.mark.parametrize(
    "copy_line",
    [
        "params = copy.deepcopy(params)",
        "params = copy.copy(params)",
        "params = deepcopy(params)",
        "params = cp.deepcopy(params)",
        "params = dc(params)",
        "params = dict(params)",
        "params = dict(params, b=0)",
        "params = params.copy()",
        "params = {**params}",
        "params = {k: v for k, v in params.items()}",
        "params: dict = dict(params)",
    ],
)
def test_ignores_default_copied_first(copy_line):
    assert _errors(f"""
    import copy
    import copy as cp
    from copy import deepcopy
    from copy import deepcopy as dc

    def f(params={{}}):
        {copy_line}
        params.update(a=1)
        params["b"] = 2
    """) == []


@pytest.mark.parametrize(
    "source",
    [
        # Only read.
        """
        def f(params={"a": 1}):
            return Model(**params, b=params["a"])
        """,
        # The modified object is a copy, not the default.
        """
        def f(params={"a": 1}):
            conf = params.copy()
            conf.update(b=2)
            params.copy().update(c=3)
        """,
        # Immutable or None defaults.
        """
        def f(params=None, sizes=(1, 2)):
            params = params or {}
            params.update(a=1)
        """,
        # A parameter without a default.
        """
        def f(params, other={}):
            params.update(a=1)
        """,
        # A nested function with its own parameter of the same name.
        """
        def f(params={}):
            def g(params):
                params.update(a=1)
            return g
        """,
        # An attribute of the same name.
        """
        class Model:
            def __init__(self, params={}):
                self.params = {}
                self.params.update(a=1)
        """,
    ],
)
def test_ignores_defaults_that_are_not_modified(source):
    assert _errors(source) == []


def test_main_reports_files_and_exit_status(tmp_path, capsys):
    bad = tmp_path / "bad.py"
    bad.write_text("def f(params={}):\n    params['a'] = 1\n")
    good = tmp_path / "good.py"
    good.write_text("def f(params={}):\n    return params\n")

    assert checker.main([str(good)]) == 0
    assert checker.main([str(good), str(bad)]) == 1
    assert f"{bad}:2: f() modifies" in capsys.readouterr().out


@pytest.mark.parametrize(
    "source",
    [
        # The copy's own right-hand side modifies the default before the copy.
        """
        def f(params={}):
            params = dict(
                params, x=params.setdefault("x", 1)
            )
        """,
        # A copy in one branch leaves the default unprotected on the other.
        """
        def f(copy_first=False, params={}):
            if copy_first:
                params = params.copy()
            params["x"] = 1
        """,
        # A loop over a new value does not run when the iterable is empty.
        """
        def f(params={}):
            for params in []:
                pass
            params["x"] = 1
        """,
        # The first iterable of a comprehension is evaluated outside it.
        """
        def f(params={}):
            return [p for params in [params.setdefault("x", [])] for p in params]
        """,
        # A later iterable is evaluated before its own target is bound.
        """
        def f(xs=(1,), params={}):
            return [y for x in xs for params in params.setdefault("x", [])]
        """,
        # Rebinding to the same object is not a copy.
        """
        def f(params={}):
            params = params
            params.update(x=1)
        """,
        # `or` returns the default itself when it is not empty.
        """
        def f(params={"a": 1}):
            params = params or {}
            params.update(x=1)
        """,
        # A conditional expression may return the default itself.
        """
        def f(flag=False, params={}):
            params = dict(params) if flag else params
            params.update(x=1)
        """,
    ],
)
def test_flags_modification_that_a_copy_does_not_cover(source):
    assert len(_errors(source)) == 1


@pytest.mark.parametrize(
    "source",
    [
        # The comprehension's loop variable shadows the parameter.
        """
        def f(params={"keep": 1}):
            return [params.clear() for params in [{"other": 2}]]
        """,
        # A copy and a modification on the same line, in that order.
        """
        def f(params={}):
            params = dict(params); params.update(a=1)
        """,
    ],
)
def test_ignores_shadowed_or_copied_on_the_same_line(source):
    assert _errors(source) == []


def test_repo_mode_skips_excluded_directories(tmp_path, capsys):
    bad = "def f(params={}):\n    params['a'] = 1\n"
    for rel in [
        "espnet2/bad.py",
        "tools/venv/lib/bad.py",
        "egs2/TEMPLATE/asr1/utils/bad.py",
        "doc/bad.py",
        ".git/bad.py",
    ]:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(bad)
    (tmp_path / "egs2/link").symlink_to(tmp_path / "espnet2")

    assert checker.repo_files(str(tmp_path)) == [str(tmp_path / "espnet2/bad.py")]
    assert checker.main(["--repo", str(tmp_path)]) == 1
    assert "checked 1 files, 1 errors" in capsys.readouterr().out


def test_main_needs_files_or_repo():
    with pytest.raises(SystemExit):
        checker.main([])


def test_flags_copy_function_not_from_the_copy_module():
    # A local deepcopy() that returns its argument is not a copy.
    errors = _errors("""
    def deepcopy(obj):
        return obj

    def f(params={}):
        params = deepcopy(params)
        params.update(a=1)
    """)
    assert len(errors) == 1
