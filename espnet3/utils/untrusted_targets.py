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

The training configs those backends rebuild their models from may not select
a component in :data:`UNTRUSTED_REFUSED_COMPONENTS` (see
:func:`check_train_configs`).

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
from pathlib import Path
from typing import Any, Mapping

import yaml
from hydra.utils import get_object
from omegaconf import OmegaConf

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

#: Components an untrusted training config may not select. S3PRL upstreams
#: such as WavLM ``eval`` strings from the checkpoint they load, and
#: ``frontend_conf.path_or_url`` can point that load at a file in the bundle.
#: ``weights_only=True`` does not stop this, because the strings are data.
UNTRUSTED_REFUSED_COMPONENTS = frozenset({"s3prl"})

#: Config keys that :class:`espnet3.publication.InferenceModel` never builds.
#: They are removed from an untrusted config before it is checked and used.
UNUSED_BY_INFERENCE_MODEL = ("dataset",)


class UntrustedTargetError(ValueError):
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
        UntrustedTargetError: If ``config`` names a target outside
            :data:`UNTRUSTED_ALLOWED_TARGETS`.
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


def _is_train_config_key(key: Any) -> bool:
    return isinstance(key, str) and (
        key == "train_config" or key.endswith("_train_config")
    )


def refused_components(config: Any) -> list[str]:
    """Return the values in ``config`` that name a refused component."""
    found = set()
    stack = [config]
    while stack:
        value = stack.pop()
        if isinstance(value, Mapping):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
        elif isinstance(value, str) and value.lower() in UNTRUSTED_REFUSED_COMPONENTS:
            found.add(value)
    return sorted(found)


def check_train_configs(model_config: Any, base_dir: str | Path) -> None:
    """Refuse training configs that select a refused component.

    The allowed ESPnet2 backends take their training config as
    ``train_config`` or ``<prefix>_train_config`` (``asr_train_config``,
    ``lm_train_config``, ...). Each one is read here, before the model is
    built, and refused if it selects a component in
    :data:`UNTRUSTED_REFUSED_COMPONENTS`. A relative path is resolved against
    ``base_dir``, the bundle root the backend is built in.

    Raises:
        UntrustedTargetError: If a training config is missing or selects a
            refused component.
    """
    if OmegaConf.is_config(model_config):
        model_config = OmegaConf.to_container(model_config, resolve=True)
    if not isinstance(model_config, Mapping):
        return
    for key, value in model_config.items():
        if not _is_train_config_key(key) or not value:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = Path(base_dir) / path
        if not path.is_file():
            raise UntrustedTargetError(
                f"`{key}` of an untrusted bundle names {value}, which is not a "
                "file in the bundle, so it cannot be checked."
            )
        with path.open(encoding="utf-8") as f:
            found = refused_components(yaml.safe_load(f))
        if found:
            raise UntrustedTargetError(
                f"`{key}` ({value}) selects {', '.join(found)}, which an "
                "untrusted bundle may not use: S3PRL upstreams evaluate "
                "strings from the checkpoint they load. Set "
                "trust_user_code=True only if you trust the publisher of this "
                "bundle."
            )
