"""Tests for ci/check_hf_trust_flags.py that need no network."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "ci" / "check_hf_trust_flags.py"
_SPEC = importlib.util.spec_from_file_location("check_hf_trust_flags", _PATH)
check = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check)

README = """\
```python
model = InferenceModel.from_pretrained("espnet/x")
model = InferenceModel.from_pretrained("espnet/x", trust_user_code=True, rate=0.25)
model = InferenceModel.from_packed(
    "pack",
    trust_user_code=True,
)
model = InferenceModel.from_packed("pack", rate=(0.25))
```
"""


def test_loader_calls_reads_every_call_to_its_closing_parenthesis():
    calls = check.loader_calls(README)
    assert len(calls) == 4
    assert calls[2].endswith("trust_user_code=True,\n)")
    assert calls[3] == 'InferenceModel.from_packed("pack", rate=(0.25))'


def test_calls_missing_trust_reports_only_calls_without_the_flag():
    missing = check.calls_missing_trust(README, needs_trust=True)
    assert missing == [
        'InferenceModel.from_pretrained("espnet/x")',
        'InferenceModel.from_packed("pack", rate=(0.25))',
    ]


def test_calls_missing_trust_is_empty_when_the_bundle_needs_no_trust():
    assert check.calls_missing_trust(README, needs_trust=False) == []


@pytest.mark.parametrize("value", ["False", "trust"])
def test_a_flag_that_is_not_true_does_not_count(value):
    readme = f'InferenceModel.from_pretrained("espnet/x", trust_user_code={value})'
    assert check.calls_missing_trust(readme, needs_trust=True) == [readme]


@pytest.mark.parametrize(
    "call",
    [
        'InferenceModel.from_pretrained(\n    "espnet/x",\n'
        "    # trust_user_code=True,\n)",
        'InferenceModel.from_pretrained("espnet/x", note="trust_user_code=True")',
        'InferenceModel.from_pretrained(<repo>, note="trust_user_code=True")',
        "InferenceModel.from_pretrained(<repo>,  # trust_user_code=True\n)",
        "InferenceModel.from_pretrained(<repo>, trust_user_code=Trueish)",
        "InferenceModel.from_pretrained(\"espnet/x\", **{'trust_user_code': True})",
    ],
)
def test_a_flag_in_a_comment_or_string_does_not_count(call):
    assert not check.passes_trust(call)


@pytest.mark.parametrize(
    "call",
    [
        'InferenceModel.from_pretrained("espnet/x", trust_user_code=True)',
        'InferenceModel.from_pretrained(\n    "espnet/x",  # comment\n'
        "    trust_user_code=True,\n)",
        "InferenceModel.from_pretrained(<your-hf-repo>, trust_user_code=True)",
    ],
)
def test_a_real_keyword_counts_even_when_the_call_does_not_parse(call):
    assert check.passes_trust(call)


@pytest.mark.parametrize(
    "call",
    [
        'InferenceModel.from_packed("bundle)", trust_user_code=True)',
        "InferenceModel.from_packed('a(b))', trust_user_code=True)",
        'InferenceModel.from_packed("""x)""", trust_user_code=True)',
        'InferenceModel.from_packed("a\\")", trust_user_code=True)',
        'InferenceModel.from_packed(\n    "x",  # see f(\n    trust_user_code=True,\n)',
    ],
)
def test_a_parenthesis_in_a_string_or_comment_does_not_end_the_call(call):
    readme = f"```python\nmodel = {call}\nprint(model)\n```\n"
    assert check.loader_calls(readme) == [call]
    assert check.calls_missing_trust(readme, needs_trust=True) == []


def test_loader_calls_reads_fenced_examples_not_prose():
    readme = (
        "See `InferenceModel.from_pretrained(...)` for the options.\n\n"
        "```python\nm = InferenceModel.from_pretrained('espnet/x')\n```\n"
    )
    assert check.loader_calls(readme) == ["InferenceModel.from_pretrained('espnet/x')"]


def test_loader_calls_reads_a_readme_without_fences_whole():
    assert check.loader_calls("InferenceModel.from_packed('p')\n") == [
        "InferenceModel.from_packed('p')"
    ]


@pytest.mark.parametrize(
    "example,call",
    [
        (
            "m = InferenceModel.from_pretrained ('espnet/x')",
            "InferenceModel.from_pretrained ('espnet/x')",
        ),
        (
            "from espnet3.publication import InferenceModel as IM\n"
            "m = IM.from_pretrained('espnet/x')",
            "IM.from_pretrained('espnet/x')",
        ),
    ],
)
def test_loader_calls_finds_spaced_and_aliased_calls(example, call):
    readme = f"```python\n{example}\n```\n"
    assert check.calls_missing_trust(readme, needs_trust=True) == [call]


def test_a_positional_flag_counts():
    assert check.passes_trust("InferenceModel.from_pretrained('espnet/x', True)")
    assert not check.passes_trust("InferenceModel.from_pretrained('espnet/x', False)")


class _FakeApi:
    pass


@pytest.mark.parametrize(
    "results,code",
    [
        ({"espnet/a": []}, 0),
        ({"espnet/a": ["InferenceModel.from_pretrained('espnet/a')"]}, 1),
        ({"espnet/a": RuntimeError("hub down")}, 2),
        # every repository was something other than an ESPnet3 bundle
        ({"espnet/a": None}, 2),
        # a scan failure wins over a missing flag
        (
            {
                "espnet/a": ["InferenceModel.from_pretrained('espnet/a')"],
                "espnet/b": RuntimeError("hub down"),
            },
            2,
        ),
    ],
)
def test_main_exit_codes(monkeypatch, capsys, results, code):
    import huggingface_hub

    def fake_check(api, repo, workdir):
        result = results[repo]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    monkeypatch.setattr(check, "_bundle_repos", lambda api, org: iter(results))
    monkeypatch.setattr(check, "_check", fake_check)
    assert check.main([]) == code


def test_main_fails_when_listing_fails(monkeypatch):
    import huggingface_hub

    def fail(api, org):
        raise RuntimeError("hub down")

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    monkeypatch.setattr(check, "_bundle_repos", fail)
    assert check.main([]) == 2


def test_bundle_repos_keeps_repositories_with_meta_yaml():
    from types import SimpleNamespace as NS

    class Api:
        def list_models(self, author, full):
            return [
                NS(id="espnet/a", siblings=[NS(rfilename="meta.yaml")]),
                NS(id="espnet/b", siblings=[NS(rfilename="exp/meta.yaml")]),
                NS(id="espnet/c", siblings=None),
            ]

    assert list(check._bundle_repos(Api(), "espnet")) == ["espnet/a"]
