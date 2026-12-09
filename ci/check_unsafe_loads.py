#!/usr/bin/env python3
"""Report calls in library code that can run code from the data they load.

Three advisories had this root cause: `torch.load(weights_only=False)` on a
checkpoint (GHSA-64f6-3gqc-r926), `yaml.Loader` on a vocoder config
(GHSA-rvjf-ppg9-9rwg), and `joblib.load` reached from a model bundle
(GHSA-rhch-h54f-88x9). Each was found by an outside reader, not by CI.

The checker walks the syntax tree of espnet/, espnet2/ and espnet3/ and
reports these calls:

  torch.load(..., weights_only=<anything but True>)
      Omitting weights_only is accepted: every supported PyTorch (>= 2.11)
      defaults it to True. A call that passes **kwargs without naming
      weights_only is reported, since the kwargs can set it. Use
      espnet2.torch_utils.safe_torch_load to unpickle behind the user's
      opt-in.
  pickle / joblib / dill / cloudpickle .load / .loads
  torch.jit.load                      a TorchScript archive carries code
  numpy.load with allow_pickle (keyword, third positional argument or
      **kwargs) set to anything but the literal False
  yaml.load with a loader other than SafeLoader/CSafeLoader,
  yaml.unsafe_load, yaml.full_load
  eval(...), exec(...)                the builtins, not Module.eval()

Names are resolved through the module's imports first, so
`import joblib as jl; jl.load(p)` and `from pickle import loads; loads(b)`
are reported as joblib.load and pickle.loads.

A call that is needed goes in ALLOWED below, keyed by file, enclosing
function and call, with the reason it is safe. CODEOWNERS sends changes to
this file to the maintainers. An entry that no longer matches a call is
reported too, so the list stays exact.

Usage:
    check_unsafe_loads.py [--repo DIR]
"""

import argparse
import ast
import sys
from collections import Counter
from pathlib import Path

PACKAGES = ("espnet", "espnet2", "espnet3")

_TORCH_GATE = "safe_torch_load gates it on ESPNET_ALLOW_UNSAFE_TORCH_LOAD"
_TRAINING_INPUT = "a path from the user's own training config, not from a model"
_INTERNAL_EVAL = "evaluates a string built from fixed attribute names, no input"

# (file, enclosing function, call) -> (number of calls, reason)
ALLOWED = {
    (
        "espnet2/torch_utils/safe_torch_load.py",
        "safe_torch_load",
        "torch.load",
    ): (1, _TORCH_GATE),
    (
        "espnet2/asr/encoder/avhubert_encoder.py",
        "AVHubertModel.forward_features",
        "eval",
    ): (
        1,
        _INTERNAL_EVAL,
    ),
    ("espnet2/layers/create_adapter_fn.py", "create_new_houlsby_module", "eval"): (
        1,
        _INTERNAL_EVAL,
    ),
    ("espnet2/tasks/enh_s2t.py", "EnhS2TTask.build_model", "eval"): (
        2,
        _INTERNAL_EVAL,
    ),
    ("espnet2/bin/lid_inference.py", "extract_embed_lid", "numpy.load"): (
        1,
        "reads the embeddings npz this function's own run wrote",
    ),
    ("espnet2/bin/rst_inference.py", "_load_vocoder", "torch.jit.load"): (
        1,
        "the user names the TorchScript vocoder on the command line",
    ),
    (
        "espnet2/rst/decoder/dac_vocoder.py",
        "DACVocoder.load_official_torchscript",
        "torch.jit.load",
    ): (
        1,
        "the official DAC TorchScript release the user selects",
    ),
    (
        "espnet2/speechlm/model/speechlm/multimodal_io/audio.py",
        "KmeansModel.__init__",
        "joblib.load",
    ): (
        1,
        "k-means from the user's config; untrusted bundles cannot build "
        "KmeansModel (espnet3.utils.untrusted_targets)",
    ),
    (
        "espnet2/tok/quantizer_differentiable_kmeans.py",
        "DifferentiableKMeans.__init__",
        "joblib.load",
    ): (
        1,
        _TRAINING_INPUT,
    ),
}


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _name(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


_ALIASES = {"np": "numpy"}
_UNPICKLERS = {"pickle", "joblib", "dill", "cloudpickle", "_pickle", "cPickle"}
_SAFE_YAML_LOADERS = ("SafeLoader", "CSafeLoader")


def _is_true(node):
    return isinstance(node, ast.Constant) and node.value is True


def _is_false(node):
    return isinstance(node, ast.Constant) and node.value is False


def import_bindings(tree):
    """Map each name an import binds in ``tree`` to the dotted name it means.

    ``import numpy as xp`` gives ``{"xp": {"numpy"}}``; ``from pickle import
    loads as pl`` gives ``{"pl": {"pickle.loads"}}``. A name imported as
    different things in different functions keeps every meaning, and each is
    checked. Relative imports are left out: they name modules of this
    package, not loaders.
    """
    bindings = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    local, target = alias.asname, alias.name
                else:
                    local = target = alias.name.split(".")[0]
                bindings.setdefault(local, set()).add(target)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                if alias.name != "*":
                    bindings.setdefault(alias.asname or alias.name, set()).add(
                        f"{node.module}.{alias.name}"
                    )
    return bindings


def _resolve(name, bindings):
    """Return every dotted name ``name`` can mean under ``bindings``."""
    head, _, rest = name.partition(".")
    heads = bindings.get(head) or {head}
    return sorted(
        f"{_ALIASES.get(h, h)}.{rest}" if rest else _ALIASES.get(h, h) for h in heads
    )


def unsafe_call(node, bindings=None):
    """Return the name of the unsafe call ``node`` makes, or None.

    ``bindings`` maps imported names to what they mean (see
    :func:`import_bindings`); without it only ``np`` is resolved.
    """
    bindings = bindings or {}
    raw = _name(node.func)
    if raw is None:
        return None
    for name in _resolve(raw, bindings):
        found = _classify(node, name, raw, bindings)
        if found:
            return found
    return None


def _classify(node, name, raw, bindings):
    keywords = {k.arg: k.value for k in node.keywords if k.arg}
    has_kwargs = any(k.arg is None for k in node.keywords)
    last = name.rsplit(".", 1)[-1]
    if name == "torch.load":
        weights_only = keywords.get("weights_only")
        if weights_only is None:
            return name if has_kwargs else None
        return None if _is_true(weights_only) else name
    if name.split(".")[0] in _UNPICKLERS and last in ("load", "loads"):
        return name
    if name == "torch.jit.load":
        return name
    if name == "numpy.load":
        # numpy.load(file, mmap_mode=None, allow_pickle=False, ...)
        allow_pickle = keywords.get("allow_pickle")
        if allow_pickle is None and len(node.args) > 2:
            allow_pickle = node.args[2]
        if allow_pickle is None:
            return name if has_kwargs else None
        return None if _is_false(allow_pickle) else name
    if name in ("yaml.unsafe_load", "yaml.full_load"):
        return name
    if name == "yaml.load":
        loader = keywords.get("Loader")
        if loader is None and len(node.args) > 1:
            loader = node.args[1]
        loader_name = _name(loader) if loader is not None else None
        meanings = _resolve(loader_name, bindings) if loader_name else [""]
        safe = all(m.endswith(_SAFE_YAML_LOADERS) for m in meanings)
        return None if safe else name
    if isinstance(node.func, ast.Name) and raw in ("eval", "exec"):
        return raw
    return None


def find_unsafe_calls(source, path):
    """Return (path, function, call, line) for each unsafe call in ``source``."""
    found = []
    scope = []

    class Visitor(ast.NodeVisitor):
        def _scoped(self, node):
            scope.append(node.name)
            self.generic_visit(node)
            scope.pop()

        visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped

        def visit_Call(self, node):
            call = unsafe_call(node, bindings)
            if call:
                found.append((path, ".".join(scope) or "<module>", call, node.lineno))
            self.generic_visit(node)

    tree = ast.parse(source, filename=path)
    bindings = import_bindings(tree)
    Visitor().visit(tree)
    return found


def check(repo, allowed=ALLOWED):
    """Return the report lines; empty when every unsafe call is allowed."""
    found = []
    for package in PACKAGES:
        for path in sorted((repo / package).rglob("*.py")):
            rel = path.relative_to(repo).as_posix()
            found += find_unsafe_calls(path.read_text(encoding="utf-8"), rel)
    counts = Counter((path, func, call) for path, func, call, _ in found)
    errors = []
    for path, func, call, line in found:
        limit = allowed.get((path, func, call), (0, None))[0]
        if counts[(path, func, call)] > limit:
            errors.append(
                f"{path}:{line}: {call} in {func} can run code from its input"
            )
    for key, (limit, _) in allowed.items():
        if counts[key] < limit:
            errors.append(
                f"{key[0]}: ALLOWED expects {limit} {key[2]} in {key[1]}, "
                f"found {counts[key]}; update ci/check_unsafe_loads.py"
            )
    return errors


def main(argv=None):
    """Print every unsafe call not in ALLOWED; exit 1 if there is one."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    errors = check(args.repo)
    for line in errors:
        print(line)
    if errors:
        print(
            "\nUse safe_torch_load, yaml.safe_load or another loader that reads "
            "data only. If the call is needed, add it to ALLOWED in "
            "ci/check_unsafe_loads.py with the reason it is safe."
        )
        return 1
    print(f"no unsafe loads outside ALLOWED in {', '.join(PACKAGES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
