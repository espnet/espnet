#!/usr/bin/env python3
"""Report ESPnet3 models on the Hub whose README example cannot load them.

    python3 ci/check_hf_trust_flags.py               # scan the espnet org
    python3 ci/check_hf_trust_flags.py --repo ORG/X  # scan the named repos

A bundle that runs an ESPnet3 system backend, or whose training config selects
S3PRL, loads only with ``InferenceModel.from_pretrained(..., trust_user_code=True)``
since 202612.post1 (GHSA-rhch-h54f-88x9). ``pack_model`` writes the flag into
the README it generates, but a README written before then, or edited by hand,
has no such guarantee: on 2026-12-08, 20 published models showed an example
that the released espnet refuses.

For each repository whose ``meta.yaml`` names an inference config (under any
file name: ``pack_model`` accepts ``yaml_files.inference_config``), this
downloads the configs,
Python files and README (never the weights), decides with the function
``pack_model`` uses (``espnet3.publication.inference_model.bundle_needs_trust``),
and reports every ``from_pretrained``/``from_packed`` call in the README that
lacks ``trust_user_code=True`` when the bundle needs it.

Exit status: 0 nothing to report, 1 some README is missing the flag, 2 the scan
itself failed (Hub unreachable, a bundle that cannot be read) - which must not
be read as "nothing to report".
"""

import argparse
import ast
import io
import re
import sys
import tempfile
import tokenize
from pathlib import Path

_LOADERS = r"\s*\.\s*from_(?:pretrained|packed)\s*\("
# ``import InferenceModel as IM`` / ``from ... import InferenceModel as IM``
_ALIAS = re.compile(r"\bInferenceModel\s+as\s+([A-Za-z_]\w*)")
# a fenced code block: ``` or ~~~, closed by the same fence
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*\n(.*?)^[ \t]*\1", re.M | re.S)


def _call_end(text: str, start: int) -> int:
    """Return the index just past the ``)`` closing the call open at ``start``.

    Parentheses inside string literals (single, double or triple quoted, with
    backslash escapes) and ``#`` comments are not counted. An unclosed call
    runs to the end of ``text``.
    """
    depth, i = 1, start
    while i < len(text) and depth:
        char = text[i]
        if char == "#":
            newline = text.find("\n", i)
            i = len(text) if newline < 0 else newline
            continue
        if char in "'\"":
            quote = text[i : i + 3] if text[i : i + 3] == char * 3 else char
            i += len(quote)
            while i < len(text) and not text.startswith(quote, i):
                i += 2 if text[i] == "\\" else 1
            i += len(quote)
            continue
        depth += {"(": 1, ")": -1}.get(char, 0)
        i += 1
    return min(i, len(text))


def loader_calls(readme: str) -> list[str]:
    """Return each ``InferenceModel.from_pretrained/from_packed(...)`` call.

    Calls are read from the README's fenced code blocks, the examples a
    reader runs, so a mention in prose is not one; a README without fenced
    blocks is read whole. ``InferenceModel`` imported under another name
    counts under that name too. A call is read up to its matching closing
    parenthesis, so arguments split over several lines are included, and a
    parenthesis inside a string or a comment does not end it.
    """
    names = {"InferenceModel", *_ALIAS.findall(readme)}
    pattern = re.compile(
        r"\b(?:" + "|".join(sorted(map(re.escape, names))) + ")" + _LOADERS
    )
    blocks = [m.group(2) for m in _FENCE.finditer(readme)] or [readme]
    return [
        block[match.start() : _call_end(block, match.end())]
        for block in blocks
        for match in pattern.finditer(block)
    ]


def passes_trust(call: str) -> bool:
    """Return whether ``call`` passes ``trust_user_code=True``.

    The flag is the keyword or the second positional argument.

    The call is parsed as Python, so a commented-out flag or the text inside a
    string does not count. A call that does not parse (README placeholders
    such as ``<repo>``) is checked on its tokens with comments and strings
    removed; a call that cannot even be tokenized counts as lacking the flag.
    """
    try:
        node = ast.parse(call, mode="eval").body
    except SyntaxError:
        node = None
    if isinstance(node, ast.Call):

        def is_true(value):
            return isinstance(value, ast.Constant) and value.value is True

        return any(
            k.arg == "trust_user_code" and is_true(k.value) for k in node.keywords
        ) or (len(node.args) > 1 and is_true(node.args[1]))
    try:
        tokens = [
            t.string
            for t in tokenize.generate_tokens(io.StringIO(call).readline)
            if t.type not in (tokenize.COMMENT, tokenize.STRING)
        ]
    except (tokenize.TokenError, SyntaxError):
        return False
    return re.search(r"\btrust_user_code\s*=\s*True\b", " ".join(tokens)) is not None


def calls_missing_trust(readme: str, needs_trust: bool) -> list[str]:
    """Return the loader calls that cannot load a bundle needing the flag."""
    if not needs_trust:
        return []
    return [call for call in loader_calls(readme) if not passes_trust(call)]


def _bundle_repos(api, org):
    """Yield every repository with a ``meta.yaml``; ``_check`` reads it."""
    for model in api.list_models(author=org, full=True):
        if "meta.yaml" in [s.rfilename for s in (model.siblings or [])]:
            yield model.id


def _check(api, repo, workdir):
    """Return the README calls missing the flag, or None if not a bundle."""
    import yaml
    from huggingface_hub import hf_hub_download, snapshot_download

    from espnet3.publication.inference_model import bundle_needs_trust

    # meta.yaml alone decides whether this is an ESPnet3 bundle, so the other
    # files are fetched only for bundles.
    meta_path = hf_hub_download(repo, "meta.yaml", cache_dir=workdir)
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = yaml.safe_load(f)
    except yaml.YAMLError:
        meta = None
    if not isinstance(meta, dict):
        # InferenceModel cannot read it either; some ESPnet2 packs hold a
        # README in meta.yaml.
        return None
    if not (meta.get("yaml_files") or {}).get("inference_config"):
        return None  # an ESPnet2 model zoo pack, not an ESPnet3 bundle
    root = Path(
        snapshot_download(
            repo,
            cache_dir=workdir,
            allow_patterns=["*.yaml", "*.yml", "*.py", "README.md"],
        )
    )
    readme_path = root / "README.md"
    readme = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
    return calls_missing_trust(readme, bundle_needs_trust(root))


def main(argv=None):
    """Scan the Hub and print a report; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--org", default="espnet")
    parser.add_argument("--repo", action="append", default=[])
    args = parser.parse_args(argv)

    from huggingface_hub import HfApi

    api = HfApi()
    failed = []
    missing = {}
    skipped = []
    with tempfile.TemporaryDirectory() as workdir:
        try:
            repos = args.repo or sorted(_bundle_repos(api, args.org))
        except Exception as e:  # noqa: BLE001 - any failure is a failed scan
            print(f"could not list {args.org} models: {e}")
            return 2
        for repo in repos:
            try:
                calls = _check(api, repo, workdir)
            except Exception as e:  # noqa: BLE001 - reported, then exit 2
                failed.append(f"{repo}: {type(e).__name__}: {e}")
                continue
            if calls is None:
                skipped.append(repo)
            elif calls:
                missing[repo] = calls
    for repo, calls in missing.items():
        print(f"{repo}: README loads it without trust_user_code=True")
        for call in calls:
            print(f"    {' '.join(call.split())}")
    for line in failed:
        print(f"could not check {line}")
    print(
        f"checked {len(repos) - len(skipped)} ESPnet3 bundles: "
        f"{len(missing)} missing the flag ({len(skipped)} other repositories skipped)"
    )
    if failed:
        return 2
    if not args.repo and len(repos) == len(skipped):
        print(f"found no ESPnet3 bundle in {args.org}: the scan checked nothing")
        return 2
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
