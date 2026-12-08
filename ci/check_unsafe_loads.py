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
      defaults it to True. Use espnet2.torch_utils.safe_torch_load to unpickle
      behind the user's opt-in.
  pickle / joblib / dill / cloudpickle .load / .loads
  torch.jit.load                      a TorchScript archive carries code
  numpy.load(..., allow_pickle=True)
  yaml.load with a loader other than SafeLoader/CSafeLoader,
  yaml.unsafe_load, yaml.full_load
  eval(...), exec(...)                the builtins, not Module.eval()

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


def unsafe_call(node):
    """Return the name of the unsafe call ``node`` makes, or None."""
    name = _name(node.func)
    if name is None:
        return None
    head, _, rest = name.partition(".")
    name = f"{_ALIASES.get(head, head)}.{rest}" if rest else head
    keywords = {k.arg: k.value for k in node.keywords if k.arg}
    last = name.rsplit(".", 1)[-1]
    if name == "torch.load":
        weights_only = keywords.get("weights_only")
        return None if weights_only is None or _is_true(weights_only) else name
    if name.split(".")[0] in _UNPICKLERS and last in ("load", "loads"):
        return name
    if name == "torch.jit.load":
        return name
    if name == "numpy.load":
        return name if _is_true(keywords.get("allow_pickle")) else None
    if name in ("yaml.unsafe_load", "yaml.full_load"):
        return name
    if name == "yaml.load":
        loader = keywords.get("Loader")
        if loader is None and len(node.args) > 1:
            loader = node.args[1]
        loader_name = _name(loader) if loader is not None else ""
        return None if (loader_name or "").endswith(_SAFE_YAML_LOADERS) else name
    if isinstance(node.func, ast.Name) and name in ("eval", "exec"):
        return name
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
            call = unsafe_call(node)
            if call:
                found.append((path, ".".join(scope) or "<module>", call, node.lineno))
            self.generic_visit(node)

    Visitor().visit(ast.parse(source, filename=path))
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
