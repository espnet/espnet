"""Test which loads ci/check_unsafe_loads.py reports or allows."""

import ast
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[2] / "ci" / "check_unsafe_loads.py"
_spec = importlib.util.spec_from_file_location("check_unsafe_loads", _SCRIPT)
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)


def _call(source):
    return checker.unsafe_call(ast.parse(source).body[0].value)


@pytest.mark.parametrize(
    "source,call",
    [
        ("torch.load(p, weights_only=False)", "torch.load"),
        ("torch.load(p, weights_only=flag)", "torch.load"),
        ("pickle.load(f)", "pickle.load"),
        ("pickle.loads(b)", "pickle.loads"),
        ("joblib.load(p)", "joblib.load"),
        ("dill.load(f)", "dill.load"),
        ("torch.jit.load(p)", "torch.jit.load"),
        ("np.load(p, allow_pickle=True)", "numpy.load"),
        ("numpy.load(p, allow_pickle=True)", "numpy.load"),
        ("yaml.load(f, Loader=yaml.Loader)", "yaml.load"),
        ("yaml.load(f, yaml.FullLoader)", "yaml.load"),
        ("yaml.load(f)", "yaml.load"),
        ("yaml.unsafe_load(f)", "yaml.unsafe_load"),
        ("yaml.full_load(f)", "yaml.full_load"),
        ("eval(s)", "eval"),
        ("exec(s)", "exec"),
    ],
)
def test_reports_loads_that_can_run_code(source, call):
    assert _call(source) == call


@pytest.mark.parametrize(
    "source",
    [
        "torch.load(p)",
        "torch.load(p, map_location='cpu', weights_only=True)",
        "np.load(p)",
        "np.load(p, allow_pickle=False)",
        "yaml.load(f, Loader=yaml.SafeLoader)",
        "yaml.load(f, yaml.CSafeLoader)",
        "yaml.safe_load(f)",
        "model.eval()",
        "build().eval()",
        "json.load(f)",
    ],
)
def test_allows_loads_that_read_data_only(source):
    assert _call(source) is None


def _repo(tmp_path, source):
    (tmp_path / "espnet2").mkdir()
    (tmp_path / "espnet2" / "m.py").write_text(source)
    return tmp_path


def test_reports_the_file_line_and_function(tmp_path):
    repo = _repo(
        tmp_path, "class A:\n    def f(self, p):\n        return pickle.load(p)\n"
    )
    assert checker.check(repo, allowed={}) == [
        "espnet2/m.py:3: pickle.load in A.f can run code from its input"
    ]


def test_allowed_counts_each_call(tmp_path):
    repo = _repo(tmp_path, "def f(s):\n    eval(s)\n    eval(s)\n")
    key = ("espnet2/m.py", "f", "eval")
    assert checker.check(repo, allowed={key: (2, "reason")}) == []
    assert len(checker.check(repo, allowed={key: (1, "reason")})) == 2


def test_reports_an_allowed_entry_that_no_longer_matches(tmp_path):
    repo = _repo(tmp_path, "def f(p):\n    return p\n")
    errors = checker.check(repo, allowed={("espnet2/m.py", "f", "eval"): (1, "r")})
    assert errors == [
        "espnet2/m.py: ALLOWED expects 1 eval in f, found 0; "
        "update ci/check_unsafe_loads.py"
    ]


# The whole repository is checked by the CLI in ci/test_python_espnet2.sh;
# these run main() on small trees.
def test_main_exits_0_when_every_unsafe_call_is_allowed(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path, "def f(s):\n    eval(s)\n")
    monkeypatch.setattr(checker, "ALLOWED", {("espnet2/m.py", "f", "eval"): (1, "r")})
    assert checker.main(["--repo", str(repo)]) == 0
    assert "no unsafe loads outside ALLOWED" in capsys.readouterr().out


def test_main_exits_1_and_reports_an_unsafe_call(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path, "def f(s):\n    eval(s)\n")
    monkeypatch.setattr(checker, "ALLOWED", {})
    assert checker.main(["--repo", str(repo)]) == 1
    assert "espnet2/m.py:2: eval in f can run code" in capsys.readouterr().out


def _found(source):
    return [call for _, _, call, _ in checker.find_unsafe_calls(source, "m.py")]


@pytest.mark.parametrize(
    "source,call",
    [
        ("from pickle import loads\nloads(b)", "pickle.loads"),
        ("from pickle import load as unpickle\nunpickle(f)", "pickle.load"),
        ("import joblib as jl\njl.load(p)", "joblib.load"),
        ("import numpy as xp\nxp.load(p, allow_pickle=True)", "numpy.load"),
        ("from numpy import load\nload(p, None, True)", "numpy.load"),
        ("from torch import load\nload(p, weights_only=False)", "torch.load"),
        ("from torch.jit import load\nload(p)", "torch.jit.load"),
        ("from yaml import Loader\nyaml.load(f, Loader=Loader)", "yaml.load"),
        # one name, two meanings in two functions
        (
            "def a(f):\n    from json import load\n    load(f)\n"
            "def b(f):\n    from pickle import load\n    load(f)\n",
            "pickle.load",
        ),
    ],
)
def test_resolves_names_through_imports(source, call):
    assert call in _found(source)


@pytest.mark.parametrize(
    "source",
    [
        "np.load(p, None, True)",
        "np.load(p, allow_pickle=flag)",
        "np.load(p, **kwargs)",
        "torch.load(p, **kwargs)",
    ],
)
def test_reports_flags_that_are_not_shown_to_be_off(source):
    assert _call(source) is not None


@pytest.mark.parametrize(
    "source",
    [
        "from json import load\nload(f)",
        "from numpy import load\nload(p)",
        "from numpy import load\nload(p, None, False)",
        "from yaml import CSafeLoader as L\nyaml.load(f, Loader=L)",
        "from torch import load\nload(p, weights_only=True, **kwargs)",
        "from .pickle import load\nload(f)",
    ],
)
def test_resolved_safe_loads_stay_allowed(source):
    assert _found(source) == []


@pytest.mark.parametrize(
    "source,expected",
    [
        # an import in another function does not reach this one
        (
            "def a(f):\n    from json import load\n    return load(f)\n"
            "def b(p):\n    from joblib import load\n    return p\n",
            [],
        ),
        # a function's own import hides the module's
        (
            "from pickle import load\n"
            "def a(f):\n    from json import load\n    return load(f)\n",
            [],
        ),
        # the module's import is seen inside a function
        ("from pickle import load\ndef a(f):\n    return load(f)\n", ["pickle.load"]),
        # an enclosing function's import is seen by a nested one
        (
            "def a():\n    import joblib as jl\n"
            "    def b(p):\n        return jl.load(p)\n    return b\n",
            ["joblib.load"],
        ),
        # a class body's import is not seen by its methods
        (
            "class A:\n    from pickle import load\n"
            "    def m(self, f):\n        return load(f)\n",
            [],
        ),
        # a parameter or an assignment hides the module's import
        ("from pickle import load\ndef a(load, f):\n    return load(f)\n", []),
        (
            "from pickle import load\n"
            "def a(f):\n    load = json_load\n    return load(f)\n",
            [],
        ),
        # both meanings of a conditional import are checked
        (
            "try:\n    import cPickle as pickle\nexcept ImportError:\n"
            "    import json as pickle\npickle.load(f)\n",
            ["cPickle.load"],
        ),
    ],
)
def test_resolves_imports_in_the_scope_of_the_call(source, expected):
    assert _found(source) == expected


@pytest.mark.parametrize(
    "source,expected",
    [
        # pickle_module turns the weights_only default off
        ("import torch, pickle\ntorch.load(p, pickle_module=pickle)\n", ["torch.load"]),
        ("import torch, pickle\ntorch.load(p, 'cpu', pickle)\n", ["torch.load"]),
        (
            "import torch, pickle\n"
            "torch.load(p, pickle_module=pickle, weights_only=True)\n",
            [],
        ),
        ("import torch\ntorch.serialization.load(p)\n", []),
        # *args can carry pickle_module or allow_pickle
        ("import torch\ntorch.load(*args)\n", ["torch.load"]),
        ("import torch\ntorch.load(p, *rest)\n", ["torch.load"]),
        ("import torch\ntorch.load(*args, weights_only=True)\n", []),
        ("import torch\ntorch.load(p, 'cpu', None, *rest)\n", []),
        ("import numpy as np\nnp.load(*args)\n", ["numpy.load"]),
        ("import numpy as np\nnp.load(*args, allow_pickle=False)\n", []),
        ("import numpy as np\nnp.load(p, None, False, *rest)\n", []),
        # pickle_module=None is the default: weights_only stays True
        ("import torch\ntorch.load(p, pickle_module=None)\n", []),
        ("import torch\ntorch.load(p, 'cpu', None)\n", []),
        (
            "import torch\ntorch.serialization.load(p, weights_only=False)\n",
            ["torch.serialization.load"],
        ),
        # weights_only defaults to False in load_state_dict_from_url
        (
            "import torch\ntorch.hub.load_state_dict_from_url(u)\n",
            ["torch.hub.load_state_dict_from_url"],
        ),
        (
            "import torch\ntorch.hub.load_state_dict_from_url(u, weights_only=True)\n",
            [],
        ),
        ("import torch\ntorch.hub.load('o/r', 'm')\n", ["torch.hub.load"]),
        ("import yaml\nyaml.load_all(s, Loader=yaml.Loader)\n", ["yaml.load_all"]),
        ("import yaml\nyaml.load_all(s, Loader=yaml.SafeLoader)\n", []),
        ("import yaml\nyaml.unsafe_load_all(s)\n", ["yaml.unsafe_load_all"]),
        ("import yaml\nyaml.full_load_all(s)\n", ["yaml.full_load_all"]),
        ("import pickle\npickle.Unpickler(f).load()\n", ["pickle.Unpickler"]),
        ("import pandas as pd\npd.read_pickle(p)\n", ["pandas.read_pickle"]),
    ],
)
def test_finds_other_loaders_that_run_code(source, expected):
    assert _found(source) == expected
