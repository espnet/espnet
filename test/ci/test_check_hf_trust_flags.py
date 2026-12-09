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
