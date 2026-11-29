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
if [ "$(ruff --version 2>/dev/null || true)" != "ruff ${version}" ]; then
    python3 -m pip install "ruff==${version}"
fi
ruff --version
ruff check --output-format full .
