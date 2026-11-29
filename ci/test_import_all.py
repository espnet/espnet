#!/usr/bin/env python3
import glob
import importlib
import os
import sys
import traceback

try:
    import k2  # noqa: F401
except Exception:
    has_k2 = False
else:
    has_k2 = True
try:
    import mir_eval  # noqa: F401
except Exception:
    has_mir_eval = False
else:
    has_mir_eval = True
# Only a missing package counts as unavailable; any other error raised while
# importing gradio or gtn stops the run.
try:
    import gradio  # noqa: F401
except ModuleNotFoundError as e:
    if e.name != "gradio":
        raise
    has_gradio = False
else:
    has_gradio = True
try:
    import gtn  # noqa: F401
except ModuleNotFoundError as e:
    if e.name != "gtn":
        raise
    has_gtn = False
else:
    has_gtn = True

# Packages that `pip install espnet[all]` does not install on Linux. A module
# whose import fails with ModuleNotFoundError for one of these is skipped; any
# other import error still fails the run.
#   cauchy_mult, kenlm, longformer: built by tools/installers
#   deepspeed: in no extra
#   gradio: the [demo] and [sds] extras, which [all] leaves out
#   h5py: the [test] extra only (legacy HDF5 readers and writers)
#   litgpt, whisper: the [sds] extra
OPTIONAL_PACKAGES = {
    "cauchy_mult",
    "deepspeed",
    "gradio",
    "h5py",
    "kenlm",
    "litgpt",
    "longformer",
    "whisper",
}

# Files that are not modules to import.
NOT_MODULES = {
    # Cython build script: importing it runs setup().
    "espnet2/gan_tts/vits/monotonic_align/setup.py",
}


def module_name_of(path):
    """Return the dotted module name of a .py file; a package for __init__.py."""
    parts = path[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def missing_optional_package(exc):
    """Return the optional package whose absence raised exc, or None.

    Only exc itself counts: an error raised while handling a missing package
    is a different failure and is reported.
    """
    if isinstance(exc, ModuleNotFoundError) and exc.name:
        top = exc.name.split(".")[0]
        if top in OPTIONAL_PACKAGES:
            return top
    return None


failed_imports = []
skipped = []
n_imported = 0
for dirname in ["espnet2", "espnet3", "egs3"]:
    for f in sorted(glob.glob(f"{dirname}/**/*.py", recursive=True)):
        f = f.replace(os.sep, "/")
        if f in NOT_MODULES:
            continue
        module_name = module_name_of(f)

        if (
            (
                not has_k2
                and (
                    module_name == "espnet2.bin.asr_inference_k2"
                    or module_name == "espnet2.bin.uasr_inference_k2"
                    or module_name == "espnet2.fst.lm_rescore"
                    or module_name == "espnet2.asr.bayes_risk_ctc"
                )
            )
            or (not has_mir_eval and module_name == "espnet2.bin.enh_scoring")
            or module_name == "espnet2.tasks.enh_asr"
            # gtn_ctc raises RuntimeError, not ModuleNotFoundError, without gtn.
            or (
                not has_gtn
                and module_name == "espnet2.legacy.nets.pytorch_backend.gtn_ctc"
            )
            # These build gradio UI objects at import time and raise
            # ImportError, not ModuleNotFoundError, without gradio.
            or (
                not has_gradio
                and module_name
                in (
                    "espnet3.publication.demo.assets",
                    "espnet3.publication.demo.session",
                )
            )
        ):
            print(f"[Skip] import {module_name}", file=sys.stderr)
            skipped.append((module_name, "listed"))
            continue
        else:
            print(f"import {module_name}", file=sys.stderr)

        try:
            importlib.import_module(module_name)
            n_imported += 1
        except Exception as e:
            package = missing_optional_package(e)
            if package is not None:
                print(f"[Skip] {module_name}: no {package}", file=sys.stderr)
                skipped.append((module_name, f"no {package}"))
                continue
            reason = traceback.format_exc()
            failed_imports.append((module_name, reason))


print(f"Imported {n_imported} modules, skipped {len(skipped)}:")
for name, why in skipped:
    print(f"  {name} ({why})")

if failed_imports:
    print(f"Error: Failed to import {len(failed_imports)} modules")
    for i, (name, reason) in enumerate(failed_imports, 1):
        print(f"[{i}] {name}\n\t{reason}\n")
    raise RuntimeError("See the errors above")
