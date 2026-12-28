#!/usr/bin/env python3
"""Report calls in library code that can run code from the data they load.

Three advisories had this root cause: `torch.load(weights_only=False)` on a
checkpoint (GHSA-64f6-3gqc-r926), `yaml.Loader` on a vocoder config
(GHSA-rvjf-ppg9-9rwg), and `joblib.load` reached from a model bundle
(GHSA-rhch-h54f-88x9). Each was found by an outside reader, not by CI.

The checker walks the syntax tree of espnet/, espnet2/ and espnet3/ and
reports these calls:

  torch.load / torch.serialization.load (..., weights_only=<anything but True>)
      Omitting weights_only is accepted when pickle_module is not given:
      every supported PyTorch (>= 2.11) then defaults it to True. With
      pickle_module it defaults to False, so the call is reported, as is one
      that passes **kwargs without naming weights_only. Use
      espnet2.torch_utils.safe_torch_load to unpickle behind the user's
      opt-in.
  torch.hub.load_state_dict_from_url unless weights_only=True (its default
      is False)
  pickle / joblib / dill / cloudpickle .load / .loads / .Unpickler
  pandas.read_pickle, shelve.open
  torch.jit.load                      a TorchScript archive carries code
  torch.hub.load                      runs the fetched repository's hubconf.py
  numpy.load with allow_pickle (keyword, third positional argument or
      **kwargs) set to anything but the literal False
  yaml.load / yaml.load_all with a loader other than SafeLoader/CSafeLoader,
  yaml.unsafe_load(_all), yaml.full_load(_all)
  eval(...), exec(...)                the builtins, not Module.eval()

Names are resolved through imports as Python scopes them: a function's own
import hides the module's, an enclosing function's import is seen inside a
nested one, a class body's is not seen by its methods, and a parameter or
assignment hides an outer import. So `import joblib as jl; jl.load(p)` and
`from pickle import loads; loads(b)` are reported as joblib.load and
pickle.loads. Calls are found by name: a loader bound to another name by
assignment (`load = pickle.load`) or imported through `global` in another
function is not followed.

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

_PINNED_HUB_REPO = "fetches a fixed repository tag written in this file"

# (file, enclosing function, call) -> (number of calls, reason)
ALLOWED = {
    ("espnet2/gan_tts/vits/vits.py", "VITS.__init__", "torch.hub.load"): (
        1,
        _PINNED_HUB_REPO,
    ),
    ("espnet2/gan_tts/jets/jets.py", "JETS.__init__", "torch.hub.load"): (
        1,
        _PINNED_HUB_REPO,
    ),
    ("espnet3/systems/snoar/src/model.py", "_load_utmos", "torch.hub.load"): (
        2,
        "utmos_repo comes from the user's own training config; SNOAR is not "
        "loadable from an untrusted bundle",
    ),
    (
        "espnet2/torch_utils/safe_torch_load.py",
        "safe_torch_load",
        "torch.load",
    ): (1, _TORCH_GATE),
    (
        "espnet3/systems/speechlm/src/utils/safe_torch_load_utils.py",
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


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
# Lambdas are scopes for the walk below (their parameters are not the
# enclosing function's names) but cannot import, so calls in them resolve
# through the enclosing scope.


def _local_names(function):
    """Return the names ``function`` binds other than by import.

    Its parameters and the names it assigns are local, so they hide an
    import of the same name in an enclosing scope.
    """
    args = function.args
    names = {
        a.arg
        for a in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *(x for x in (args.vararg, args.kwarg) if x),
        )
    }
    stack = list(ast.iter_child_nodes(function))
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPES):
            if not isinstance(node, ast.Lambda):
                names.add(node.name)
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        stack.extend(ast.iter_child_nodes(node))
    return names


def import_bindings(scope):
    """Map each name an import in ``scope`` binds to the dotted names it means.

    Only imports that belong to ``scope`` itself count: those in a nested
    function or class bind names in that scope instead. ``import numpy as
    xp`` gives ``{"xp": {"numpy"}}``; ``from pickle import loads as pl``
    gives ``{"pl": {"pickle.loads"}}``. A name imported twice in the scope
    (``try: import cPickle as pickle except ImportError: import pickle``)
    keeps both meanings, and each is checked. Relative imports are left out:
    they name modules of this package, not loaders.
    """
    bindings = {}
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPES):
            continue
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
        stack.extend(ast.iter_child_nodes(node))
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


_TORCH_LOADS = ("torch.load", "torch.serialization.load")
# Calls that run code from what they read whatever their arguments are.
_ALWAYS_UNSAFE = {
    "torch.jit.load",  # a TorchScript archive carries code
    "torch.hub.load",  # runs the hubconf.py of the repository it fetches
    "yaml.unsafe_load",
    "yaml.full_load",
    "yaml.unsafe_load_all",
    "yaml.full_load_all",
    "pandas.read_pickle",
    "shelve.open",  # values are pickled
}


def _is_none(node):
    return isinstance(node, ast.Constant) and node.value is None


def _classify(node, name, raw, bindings):
    keywords = {k.arg: k.value for k in node.keywords if k.arg}
    has_kwargs = any(k.arg is None for k in node.keywords)
    last = name.rsplit(".", 1)[-1]

    # positions from the first *args on are unknown
    starred = next(
        (i for i, a in enumerate(node.args) if isinstance(a, ast.Starred)), None
    )
    written = len(node.args) if starred is None else starred

    def argument(keyword, position):
        if keyword in keywords:
            return keywords[keyword]
        return node.args[position] if position < written else None

    def unknown(keyword, position):
        """Whether **kwargs or *args may set an argument not written out."""
        if keyword in keywords or position < written:
            return False
        return has_kwargs or starred is not None

    if name in _TORCH_LOADS:
        # torch.load(f, map_location=None, pickle_module=None, *, weights_only)
        # An omitted weights_only defaults to True only when pickle_module is
        # not given (torch.serialization._default_to_weights_only).
        weights_only = keywords.get("weights_only")
        if weights_only is not None:
            return None if _is_true(weights_only) else name
        pickle_module = argument("pickle_module", 2)
        if pickle_module is not None and not _is_none(pickle_module):
            return name
        return name if has_kwargs or unknown("pickle_module", 2) else None
    if name == "torch.hub.load_state_dict_from_url":
        # weights_only defaults to False here
        return None if _is_true(argument("weights_only", 6)) else name
    if name in _ALWAYS_UNSAFE:
        return name
    if name.split(".")[0] in _UNPICKLERS and last in ("load", "loads", "Unpickler"):
        return name
    if name == "numpy.load":
        # numpy.load(file, mmap_mode=None, allow_pickle=False, ...)
        allow_pickle = argument("allow_pickle", 2)
        if allow_pickle is None:
            return name if unknown("allow_pickle", 2) else None
        return None if _is_false(allow_pickle) else name
    if name in ("yaml.load", "yaml.load_all"):
        loader = argument("Loader", 1)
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
    tree = ast.parse(source, filename=path)
    # Names visible where a call is made, resolved as Python does: a name a
    # function imports is local to it and hides the same name outside;
    # enclosing functions and the module are visible inside; a class body's
    # imports are not visible to its methods.
    visible = [import_bindings(tree)]  # what code in the current scope sees
    inherited = [visible[0]]  # what a function nested here sees

    class Visitor(ast.NodeVisitor):
        def _function(self, node):
            names = {
                key: value
                for key, value in inherited[-1].items()
                if key not in _local_names(node)
            }
            names.update(import_bindings(node))
            visible.append(names)
            inherited.append(names)
            self._enter(node)
            visible.pop()
            inherited.pop()

        def visit_ClassDef(self, node):
            visible.append({**inherited[-1], **import_bindings(node)})
            inherited.append(inherited[-1])
            self._enter(node)
            visible.pop()
            inherited.pop()

        def _enter(self, node):
            scope.append(node.name)
            self.generic_visit(node)
            scope.pop()

        visit_FunctionDef = visit_AsyncFunctionDef = _function

        def visit_Call(self, node):
            call = unsafe_call(node, visible[-1])
            if call:
                found.append((path, ".".join(scope) or "<module>", call, node.lineno))
            self.generic_visit(node)

    Visitor().visit(tree)
    return found


def check(repo, allowed=None):
    """Return the report lines; empty when every unsafe call is allowed.

    ``allowed`` defaults to :data:`ALLOWED`.
    """
    allowed = ALLOWED if allowed is None else allowed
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
