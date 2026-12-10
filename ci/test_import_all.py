#!/usr/bin/env python3
import fnmatch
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
# importing gradio stops the run.
try:
    import gradio  # noqa: F401
except ModuleNotFoundError as e:
    if e.name != "gradio":
        raise
    has_gradio = False
else:
    has_gradio = True

# Modules allowed to fail with ModuleNotFoundError, and for which packages.
# Keys are fnmatch patterns over module names. Every package here is one that
# `pip install espnet[all]` does not install on Linux. Any other module that
# needs one of these packages at import time, and any other import error,
# fails the run.
OPTIONAL_IMPORTS = {
    # Built by tools/installers.
    "espnet2.asr.state_spaces.cauchy": {"cauchy_mult"},
    "espnet2.legacy.nets.pytorch_backend.transformer.longformer_attention": {
        "longformer"
    },
    "espnet2.legacy.nets.scorers.ngram": {"kenlm"},
    # In no extra.
    "espnet2.speechlm.trainer.deepspeed_trainer": {"deepspeed"},
    # RL post-training: Ray, Miles and SGLang come from
    # tools/installers/install_miles_async_env.sh, and vLLM is installed by
    # hand for the OWSM export. Only the modules that subclass or register
    # with these libraries import them at module level.
    "espnet2.rl.miles.actor": {"ray", "miles"},
    "espnet2.rl.miles.components": {"ray", "miles"},
    "espnet2.s2t.rl.vllm_export": {"vllm"},
    "espnet2.speechlm.model.speechlm.rl.bagpiper.sampling": {"sglang"},
    "espnet2.speechlm.model.speechlm.rl.bagpiper.sglang_model": {"sglang"},
    "espnet2.speechlm.rl.sglang_model": {"sglang"},
    "espnet2.speechlm.rl.sglang_multistream": {"sglang"},
    # The [test] extra only: legacy HDF5 readers and writers.
    "espnet2.legacy.transform.cmvn": {"h5py"},
    "espnet2.legacy.transform.perturb": {"h5py"},
    "espnet2.legacy.utils.cli_readers": {"h5py"},
    "espnet2.legacy.utils.cli_writers": {"h5py"},
    "espnet2.legacy.utils.io_utils": {"h5py"},
    # The [sds] extra, which [all] leaves out.
    "espnet2.sds.end_to_end.mini_omni.inference": {"litgpt", "whisper"},
    "espnet2.sds.end_to_end.mini_omni.litgpt": {"litgpt"},
    "espnet2.sds.end_to_end.mini_omni.litgpt.*": {"litgpt"},
    # The [demo] and [sds] extras: the gradio app of each egs3 recipe.
    "egs3.*.src.app": {"gradio"},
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


def missing_optional_package(module_name, exc):
    """Return the package whose absence module_name may fail on, or None.

    Only exc itself counts: an error raised while handling a missing package
    is a different failure and is reported.
    """
    if not (isinstance(exc, ModuleNotFoundError) and exc.name):
        return None
    # exc.name is the top-level package only when the package itself is
    # absent; a missing submodule of an installed package is a failure.
    for pattern, packages in OPTIONAL_IMPORTS.items():
        if exc.name in packages and fnmatch.fnmatchcase(module_name, pattern):
            return exc.name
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
            package = missing_optional_package(module_name, e)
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
