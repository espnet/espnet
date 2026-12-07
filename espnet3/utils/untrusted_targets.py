"""Hydra targets that a model bundle may build without ``trust_user_code``.

A published bundle is loaded with ``trust_user_code=False`` by default. Hydra
calls every ``_target_`` in the bundle's configs with the arguments written
next to it, so the bundle chooses both the callable and its arguments. Checking
the target's namespace is therefore not enough: an ESPnet class that unpickles
a file named by an argument runs code from the bundle. This module keeps an
explicit list of the classes a bundle may build, each one reviewed for what it
does with bundle-supplied arguments, and refuses every other target.

The check covers two places:

- the inference config, before anything is built
  (:func:`disallowed_targets`, called by
  :meth:`espnet3.publication.InferenceModel.from_packed`), and
- configs that an allowed class reads from the bundle and builds while the
  bundle loads, such as the training config ``F5TTSInference`` rebuilds its
  model from. Code that builds from such a config calls
  :func:`checked_instantiate` or :func:`checked_task_class`. These check the
  targets only inside :func:`untrusted_load`, which ``from_packed`` enters
  while it builds an untrusted bundle.

To add a class, read its constructor and every helper it calls with bundle
arguments. A class qualifies only if it never deserializes a file with pickle
(``joblib.load``, ``pickle.load``, ``torch.load(weights_only=False)``), never
imports or calls a name taken from an argument, and builds nested objects only
through :func:`checked_instantiate` or :func:`checked_task_class`.
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Mapping

from hydra.utils import get_object, instantiate
from omegaconf import OmegaConf

UNTRUSTED_ALLOWED_TARGETS = frozenset(
    {
        # Inference runtime.
        "espnet3.systems.base.inference_provider.InferenceProvider",
        "espnet3.systems.base.inference_runner.InferenceRunner",
        "espnet3.components.data.data_organizer.DataOrganizer",
        # ESPnet2 inference backends. Models are rebuilt from the task
        # registries and weights are read with safe_torch_load.
        "espnet2.bin.asr_inference.Speech2Text",
        "espnet2.bin.asr_transducer_inference.Speech2Text",
        "espnet2.bin.s2t_inference.Speech2Text",
        "espnet2.bin.cls_inference.Classification",
        "espnet2.bin.gan_codec_inference.AudioCoding",
        # ESPnet3 system backends and runners.
        "espnet3.systems.esp2_asr.inference.ASRInferenceRunner",
        "espnet3.systems.esp2_cls.src.inference_runner.ESP2CLSInferenceRunner",
        "espnet3.systems.esp2_codec.src.inference_runner.CodecInferenceRunner",
        "espnet3.systems.esp2_enh.src.inference.Inference",
        "espnet3.systems.esp2_lid.src.inference_runner.ESP2LIDInferenceRunner",
        "espnet3.systems.esp2_lid.src.speech2language.Speech2Language",
        "espnet3.systems.esp2_s2t.src.inference_runner.ESP2S2TInferenceRunner",
        "espnet3.systems.esp2_s2t.src.sot.inference_runner.SotInferenceRunner",
        "espnet3.systems.esp2_s2t.src.sot.s2t_inference.Speech2Text",
        "espnet3.systems.esp2_spk.src.inference_runner.ESP2SPKInferenceRunner",
        "espnet3.systems.esp2_spk.src.speech2score.TrialScorer",
        "espnet3.systems.esp2_st.src.backend.Speech2TextShortSafe",
        "espnet3.systems.esp2_st.src.inference_runner.ESP2STInferenceRunner",
        "espnet3.systems.f5tts.src.inference.F5TTSInference",
        "espnet3.systems.lace.src.inference.inference.LACEAudioCoding",
        "espnet3.systems.lace.src.inference.inference_runner.LACEInferenceRunner",
        "espnet3.systems.snoar.inference.SNOAREnhancer",
        "espnet3.systems.snoar.inference.SNOARInferenceRunner",
        # Models that allowed backends rebuild from a bundled training config.
        "espnet3.systems.f5tts.src.f5tts.F5TTS",
        "espnet3.systems.snoar.src.model.SNOARModel",
    }
)

# Task classes may come from these modules. A task builds its model only
# from its own class-choice registries.
_UNTRUSTED_TASK_PREFIXES = ("espnet2.tasks.", "espnet3.systems.")

_UNTRUSTED_LOAD: ContextVar[bool] = ContextVar("espnet3_untrusted_load", default=False)


class UntrustedTargetError(ValueError):
    """Raised when an untrusted bundle names a target outside the allowlist."""


@contextmanager
def untrusted_load() -> Iterator[None]:
    """Check every target built from a bundle config inside this block.

    :meth:`espnet3.publication.InferenceModel.from_packed` enters this block
    while it builds a bundle loaded with ``trust_user_code=False``.
    """
    token = _UNTRUSTED_LOAD.set(True)
    try:
        yield
    finally:
        _UNTRUSTED_LOAD.reset(token)


def in_untrusted_load() -> bool:
    """Return whether the current code runs inside :func:`untrusted_load`."""
    return _UNTRUSTED_LOAD.get()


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


def _qualified_name(obj: Any) -> str | None:
    """Return ``<module>.<qualname>`` of an object, or None."""
    module = getattr(obj, "__module__", None)
    qualname = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
    if not module or not qualname:
        return None
    return f"{module}.{qualname}"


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
        origin = _qualified_name(obj)
        if not inspect.isclass(obj) or origin != target:
            disallowed.add(f"{target} (resolves to {origin})")
    return sorted(disallowed)


def _refusal(disallowed: list[str], source: str) -> UntrustedTargetError:
    return UntrustedTargetError(
        f"{source} builds targets that a bundle loaded with "
        "trust_user_code=False may not build: "
        + ", ".join(disallowed)
        + ". Hydra calls every `_target_` with the arguments the bundle "
        "gives it, so loading this bundle would run them. Set "
        "trust_user_code=True only if you trust the publisher of this bundle."
    )


def check_targets(config: Any, source: str) -> None:
    """Refuse targets outside the allowlist; ``source`` names the config."""
    disallowed = disallowed_targets(config)
    if disallowed:
        raise _refusal(disallowed, source)


def checked_instantiate(config: Any, *args: Any, source: str, **kwargs: Any) -> Any:
    """Instantiate ``config``, checking its targets during an untrusted load.

    Use this instead of ``hydra.utils.instantiate`` for a config read from a
    file that a bundle can supply.

    Args:
        config: The config to instantiate.
        *args: Passed to ``hydra.utils.instantiate``.
        source: Name of the config in the error message, e.g. the file path.
        **kwargs: Passed to ``hydra.utils.instantiate``.

    Raises:
        UntrustedTargetError: Inside :func:`untrusted_load`, if the config
            names a target outside :data:`UNTRUSTED_ALLOWED_TARGETS`.
    """
    if in_untrusted_load():
        check_targets(config, source)
    return instantiate(config, *args, **kwargs)


def checked_task_class(task_path: str) -> type:
    """Return the ESPnet task class ``task_path``, checked during an untrusted load.

    Inside :func:`untrusted_load` the class must be a subclass of
    :class:`espnet2.tasks.abs_task.AbsTask` defined under ``espnet2.tasks`` or
    ``espnet3.systems``.

    Raises:
        UntrustedTargetError: If the check fails.
    """
    if in_untrusted_load() and not task_path.startswith(_UNTRUSTED_TASK_PREFIXES):
        raise _refusal([task_path], "The bundle's task")
    task_class = get_object(task_path)
    if in_untrusted_load():
        from espnet2.tasks.abs_task import AbsTask

        origin = _qualified_name(task_class) or ""
        if not (
            inspect.isclass(task_class)
            and issubclass(task_class, AbsTask)
            and origin.startswith(_UNTRUSTED_TASK_PREFIXES)
        ):
            raise _refusal([f"{task_path} (resolves to {origin})"], "The bundle's task")
    return task_class
