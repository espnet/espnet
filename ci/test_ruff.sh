#!/usr/bin/env bash

# Lint the repository with ruff, at the version pre-commit uses.
# The rules and excluded paths are in [tool.ruff] in pyproject.toml.

set -euo pipefail

version=$(awk '/astral-sh\/ruff-pre-commit/ {found = 1}
    found && /rev:/ {sub(/.*rev: *v/, ""); print; exit}' .pre-commit-config.yaml)
if [ -z "${version}" ]; then
    echo "Error: no ruff-pre-commit rev in .pre-commit-config.yaml" >&2
    exit 1
fi
installed=$(python3 -m ruff --version 2>/dev/null || true)
if [ "${installed}" != "ruff ${version}" ]; then
    echo "Error: expected ruff ${version} in the active Python environment; found ${installed:-no Ruff}." >&2
    echo "Install the test dependencies or run: python3 -m pip install ruff==${version}" >&2
    exit 1
fi
printf '%s\n' "${installed}"
# CI installs third-party code in-tree: kaldi, moses, fairseq, ... under
# tools/ and bats under test_utils/. ruff does not reliably skip them through
# .gitignore there (a debian12 job reported 25,338 errors in them), so they
# are excluded by path, as pycodestyle excluded them.
python3 -m ruff check --output-format full \
    --extend-exclude tools,test_utils/bats-core,test_utils/bats-support,test_utils/bats-assert \
    .

# Check ESPnet's own tools without scanning installed dependencies.
python3 -m ruff check --output-format full tools/check_install.py tools/test_soundfile.py
