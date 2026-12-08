"""Hydra targets that a model bundle may build without ``trust_user_code``.

A published bundle is loaded with ``trust_user_code=False`` by default. Hydra
calls every ``_target_`` in the bundle's inference config with the arguments
written next to it, so the bundle chooses both the class and its arguments.
A namespace check cannot make that safe: many ESPnet classes read further
files or configs named by their arguments, and some of those build more
classes or unpickle data.

Without trust, a bundle may therefore build only the classes listed here:

- the ESPnet2 inference backends in ``espnet2.bin``. They rebuild the model
  from the task's class-choice registries and read weights with
  ``safe_torch_load``, the same path as loading an ESPnet2 model-zoo model;
- the shared :class:`InferenceProvider`; and
- the runners that format those backends' outputs. Runners are looked up as
  classes and never constructed with bundle arguments.

The config may not pass positional arguments (``_args_``). While the model
is built, :mod:`espnet2.utils.untrusted_bundle` checks the training configs
and model files the backends actually read: they must lie in the bundle, and
the training configs may not select S3PRL.

ESPnet3 system backends (F5-TTS, LACE, SNOAR, the ESPnet3 speaker, language
ID, ST and enhancement backends) rebuild their models from bundled configs
with further Hydra targets, so their bundles load only with
``trust_user_code=True``.

To add a class, read its constructor and every helper it calls with bundle
arguments. It qualifies only if it never deserializes a file with pickle
(``joblib.load``, ``pickle.load``, ``torch.load(weights_only=False)``), never
imports or calls a name taken from an argument or from a file it reads, and
never instantiates a Hydra config it reads from the bundle.
"""

from __future__ import annotations

import inspect
from typing import Any, Mapping

from hydra.utils import get_object
from omegaconf import OmegaConf

from espnet2.utils.untrusted_bundle import UntrustedBundleError

UNTRUSTED_ALLOWED_TARGETS = frozenset(
    {
        # Shared runtime.
        "espnet3.systems.base.inference_provider.InferenceProvider",
        "espnet3.systems.base.inference_runner.InferenceRunner",
        # ESPnet2 inference backends.
        "espnet2.bin.asr_inference.Speech2Text",
        "espnet2.bin.asr_transducer_inference.Speech2Text",
        "espnet2.bin.s2t_inference.Speech2Text",
        "espnet2.bin.cls_inference.Classification",
        "espnet2.bin.gan_codec_inference.AudioCoding",
        # Output formatting for those backends.
        "espnet3.systems.esp2_asr.inference.ASRInferenceRunner",
        "espnet3.systems.esp2_cls.src.inference_runner.ESP2CLSInferenceRunner",
        "espnet3.systems.esp2_codec.src.inference_runner.CodecInferenceRunner",
        "espnet3.systems.esp2_s2t.src.inference_runner.ESP2S2TInferenceRunner",
    }
)

#: Config keys that :class:`espnet3.publication.InferenceModel` never builds.
#: They are removed from an untrusted config before it is checked and used.
UNUSED_BY_INFERENCE_MODEL = ("dataset",)


class UntrustedTargetError(UntrustedBundleError):
    """Raised when an untrusted bundle names a target outside the allowlist."""


def iter_target_strings(config: Any) -> list[str]:
    """Return every ``_target_`` string in a config tree.

    Hydra instantiates recursively, so a ``_target_`` nested inside an
    argument is built just like a top-level one.
    """
    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=False)
    targets = []
    stack = [config]
    while stack:
        value = stack.pop()
        if isinstance(value, Mapping):
            target = value.get("_target_")
            if isinstance(target, str):
                targets.append(target)
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
    return targets


def _has_positional_args(config: Any) -> bool:
    """Return whether any mapping in ``config`` has an ``_args_`` key."""
    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=False)
    stack = [config]
    while stack:
        value = stack.pop()
        if isinstance(value, Mapping):
            if "_args_" in value:
                return True
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
    return False


def disallowed_targets(config: Any) -> list[str]:
    """Return the targets in ``config`` that an untrusted bundle may not build.

    A target is allowed only if the name as written is in
    :data:`UNTRUSTED_ALLOWED_TARGETS` and it resolves to that same class.
    Names outside the list are not imported.
    """
    disallowed = set()
    for target in iter_target_strings(config):
        if target not in UNTRUSTED_ALLOWED_TARGETS:
            disallowed.add(target)
            continue
        try:
            obj = get_object(target)
        except Exception:
            disallowed.add(f"{target} (does not resolve)")
            continue
        origin = f"{getattr(obj, '__module__', '')}.{getattr(obj, '__qualname__', '')}"
        if not inspect.isclass(obj) or origin != target:
            disallowed.add(f"{target} (resolves to {origin})")
    return sorted(disallowed)


def check_targets(config: Any, source: str) -> None:
    """Refuse targets outside the allowlist; ``source`` names the config.

    Raises:
        UntrustedTargetError: If ``config`` passes positional arguments or
            names a target outside :data:`UNTRUSTED_ALLOWED_TARGETS`.
    """
    disallowed = disallowed_targets(config)
    if disallowed:
        raise UntrustedTargetError(
            f"{source} builds targets that a bundle loaded with "
            "trust_user_code=False may not build: "
            + ", ".join(disallowed)
            + ". Hydra calls every `_target_` with the arguments the bundle "
            "gives it, so loading this bundle would run them. Set "
            "trust_user_code=True only if you trust the publisher of this "
            "bundle."
        )
    if _has_positional_args(config):
        raise UntrustedTargetError(
            f"{source} passes positional arguments (`_args_`), which a bundle "
            "loaded with trust_user_code=False may not use. Pass the "
            "arguments by name."
        )
