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

For each repository with an inference config, this downloads the configs,
Python files and README (never the weights), decides with the function
``pack_model`` uses (``espnet3.publication.inference_model.bundle_needs_trust``),
and reports every ``from_pretrained``/``from_packed`` call in the README that
lacks ``trust_user_code=True`` when the bundle needs it.

Exit status: 0 nothing to report, 1 some README is missing the flag, 2 the scan
itself failed (Hub unreachable, a bundle that cannot be read) - which must not
be read as "nothing to report".
"""

import argparse
import re
import sys
import tempfile
from pathlib import Path

_CALL = re.compile(r"InferenceModel\.from_(?:pretrained|packed)\(")


def loader_calls(readme: str) -> list[str]:
    """Return each ``InferenceModel.from_pretrained/from_packed(...)`` call.

    A call is read up to its matching closing parenthesis, so arguments split
    over several lines are included.
    """
    calls = []
    for match in _CALL.finditer(readme):
        depth, end = 1, match.end()
        while end < len(readme) and depth:
            depth += {"(": 1, ")": -1}.get(readme[end], 0)
            end += 1
        calls.append(readme[match.start() : end])
    return calls


def calls_missing_trust(readme: str, needs_trust: bool) -> list[str]:
    """Return the loader calls that cannot load a bundle needing the flag."""
    if not needs_trust:
        return []
    return [
        call
        for call in loader_calls(readme)
        if not re.search(r"trust_user_code\s*=\s*True", call)
    ]


def _bundle_repos(api, org):
    for model in api.list_models(author=org, full=True):
        names = [s.rfilename for s in (model.siblings or [])]
        if "meta.yaml" in names and any(n.endswith("inference.yaml") for n in names):
            yield model.id


def _check(api, repo, workdir):
    """Return the README calls missing the flag, or None if not a bundle."""
    import yaml
    from huggingface_hub import snapshot_download

    from espnet3.publication.inference_model import bundle_needs_trust

    root = Path(
        snapshot_download(
            repo,
            cache_dir=workdir,
            allow_patterns=["*.yaml", "*.yml", "*.py", "README.md"],
        )
    )
    with (root / "meta.yaml").open(encoding="utf-8") as f:
        meta = yaml.safe_load(f) or {}
    if not (meta.get("yaml_files") or {}).get("inference_config"):
        return None  # an ESPnet2 model zoo pack, not an ESPnet3 bundle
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
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
