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
