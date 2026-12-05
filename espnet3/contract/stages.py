"""Checking a system's declared stage order against its own methods."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, kw_only=True)
class StageSpec:
    """One stage of a system: its method name, config role, and log path.

    Args:
        name: The stage method name on the system (e.g. ``"train"``).
        config: The config role the stage runs on - a non-empty
            identifier naming an ``*_config`` constructor argument the
            system takes (``"training"`` -> ``training_config``). A
            system's full set of roles is derived from its ``stages``
            (see :func:`roles`); there is no separate, fixed role list.
            One role is enough: a stage's resolved config already carries
            every preceding stage's settings, so a stage that reads an
            earlier role's keys inherits them through the stage order
            rather than declaring that role itself.
        log_dir: A dotted key inside the role's config whose value is the
            stage's log directory (e.g. ``"exp_dir"``, ``"pack.out_dir"``);
            ``None`` falls back to the system's own default log directory.

    Examples:
        >>> StageSpec(name="train", config="training", log_dir="exp_dir")
        StageSpec(name='train', config='training', log_dir='exp_dir')
        >>> StageSpec(name="pack_model", config="publication")
        StageSpec(name='pack_model', config='publication', log_dir=None)
    """

    name: str
    config: str
    log_dir: str | None = None
    dir_aliases: tuple[str, ...] = ()


def _validate_config_role(cls_name: str, stage_name: str, config: Any) -> str:
    """Return ``config`` as a validated role identifier.

    Raises:
        StageContractError: ``config`` is not a non-empty identifier.
    """
    if not isinstance(config, str):
        raise StageContractError(
            f"{cls_name} stage {stage_name!r}: config must be a str, " f"not {config!r}"
        )
    if not config.isidentifier():
        raise StageContractError(
            f"{cls_name} stage {stage_name!r}: config role must be a "
            f"non-empty identifier, not {config!r}"
        )
    return config


class StageContractError(ValueError):
    """A system's declared stages, or a stage request, are invalid.

    Raised when a system's declared stages do not match its own methods,
    or when a requested stage's config role was not given.

    Examples:
        >>> raise StageContractError("ASRSystem has no stage 'decode'")
        Traceback (most recent call last):
        espnet3.contract.stages.StageContractError: ASRSystem ...
    """


def check_stage_contract(cls: type) -> None:
    """Raise unless ``cls`` declares a valid, complete ``stages`` tuple.

    Checked once, when ``cls`` is defined (``BaseSystem.__init_subclass__``):
    ``stages`` is a non-empty tuple of :class:`StageSpec` with distinct
    names, each naming one or more non-empty identifier ``config`` role(s)
    and a callable method of that name on ``cls``. Every public callable
    ``cls`` defines (not starting with ``_``) must also be one of the
    declared stage names - a system has no other public surface.

    The "public method" scan intentionally looks only at ``vars(cls)``
    (``cls.__dict__``), not the full MRO: it checks what ``cls`` itself
    newly defines or overrides, not methods it merely inherits unchanged.
    This is deliberate, not an oversight - each class in the hierarchy is
    checked once, when it is itself defined (``__init_subclass__`` checks
    every subclass automatically; ``BaseSystem`` has no superclass to
    trigger that hook, so its own module calls this function on itself
    explicitly), against the ``stages`` tuple in effect *at that point*.
    A method already validated on a parent does not need
    re-validating on every child that leaves it untouched. The one case
    this does not catch: a subclass that *narrows* ``stages`` (drops a
    name a parent declared) without also removing or privatizing the
    inherited method of that name - the now-undeclared method stays
    inherited, not locally defined, so this scan does not see it. No
    system in this codebase does that today; every subclass only adds to
    or overrides ``BaseSystem.stages``, never narrows it.

    Args:
        cls: The system class being defined.

    Raises:
        StageContractError: ``stages`` is malformed, a declared stage has
            no matching method, or a public method is not declared as a
            stage.

    Examples:
        >>> class BadSystem:
        ...     stages = ()
        >>> check_stage_contract(BadSystem)
        Traceback (most recent call last):
        espnet3.contract.stages.StageContractError: BadSystem.stages must ...
    """
    stages = getattr(cls, "stages", None)
    if (
        not isinstance(stages, tuple)
        or not stages
        or not all(isinstance(s, StageSpec) for s in stages)
    ):
        raise StageContractError(
            f"{cls.__qualname__}.stages must be a non-empty tuple of StageSpec"
        )
    names = [s.name for s in stages]
    if len(set(names)) != len(names):
        raise StageContractError(f"{cls.__qualname__}.stages repeats a name: {names}")
    for spec in stages:
        _validate_config_role(cls.__qualname__, spec.name, spec.config)
        if spec.log_dir is not None and not isinstance(spec.log_dir, str):
            raise StageContractError(
                f"{cls.__qualname__} stage {spec.name!r}: log_dir must be a "
                "str or None"
            )
        if not callable(getattr(cls, spec.name, None)):
            raise StageContractError(
                f"{cls.__qualname__} declares stage {spec.name!r} but defines "
                "no method of that name"
            )

    declared = set(names)
    for attr_name, attr in vars(cls).items():
        if attr_name.startswith("_") or not callable(attr):
            continue
        if attr_name not in declared:
            raise StageContractError(
                f"{cls.__qualname__}.{attr_name} is public but not a stage; "
                f"make it a stage or rename it _{attr_name}"
            )


def stage_names(system_cls: type) -> list[str]:
    """Return ``system_cls``'s stage names, in declared order.

    Examples:
        >>> class ExampleSystem:
        ...     stages = (StageSpec(name="train", config="training"),)
        >>> stage_names(ExampleSystem)
        ['train']
    """
    return [s.name for s in system_cls.stages]


def roles(system_cls: type) -> tuple[str, ...]:
    """Return ``system_cls``'s config roles, in stage order, without duplicates.

    Derived from each declared stage's :attr:`StageSpec.config` - there is
    no separate, fixed role list to keep in sync with what a system
    actually declares.

    Examples:
        >>> class ExampleSystem:
        ...     stages = (
        ...         StageSpec(name="train", config="training"),
        ...         StageSpec(name="infer", config="inference"),
        ...         StageSpec(name="measure", config="inference"),
        ...     )
        >>> roles(ExampleSystem)
        ('training', 'inference')
    """
    seen: dict[str, None] = {}
    for spec in system_cls.stages:
        seen.setdefault(spec.config, None)
    return tuple(seen)


def stage_spec(system_cls: type, name: str) -> StageSpec:
    """Return the declared :class:`StageSpec` named ``name`` on ``system_cls``.

    Raises:
        StageContractError: No stage named ``name`` is declared.

    Examples:
        >>> class ExampleSystem:
        ...     stages = (
        ...         StageSpec(name="train", config="training", log_dir="exp_dir"),
        ...     )
        >>> stage_spec(ExampleSystem, "train").config
        'training'
    """
    for spec in system_cls.stages:
        if spec.name == name:
            return spec
    raise StageContractError(
        f"{system_cls.__name__} has no stage {name!r}; declared stages are "
        f"{stage_names(system_cls)}"
    )


def resolve_stage_log_dir(config: Any, spec: StageSpec) -> Path | None:
    """Return a stage's log directory from its own merged config, if any.

    A pure function: reads ``spec.log_dir`` (a dotted key, e.g.
    ``"exp_dir"``, ``"pack.out_dir"``) off ``config``. Returns ``None``
    when ``spec.log_dir`` is unset or the key has no value in ``config``,
    leaving the fallback (the system's experiment directory, then a
    generic default) to the caller. ``config`` is the stage's own,
    already-merged config - when a stage declares more than one role
    (:attr:`StageSpec.config` as a tuple), the caller is responsible for
    merging those roles' configs into one before calling this (see
    ``espnet3.utils.stage_configs``); this function does not pick among
    roles itself.

    Examples:
        >>> from omegaconf import OmegaConf
        >>> spec = StageSpec(name="train", config="training", log_dir="exp_dir")
        >>> resolve_stage_log_dir(OmegaConf.create({"exp_dir": "exp"}), spec)
        PosixPath('exp')
        >>> resolve_stage_log_dir(OmegaConf.create({}), spec) is None
        True
    """
    from omegaconf import OmegaConf

    if config is None or not spec.log_dir:
        return None
    value = OmegaConf.select(config, spec.log_dir)
    return Path(value) if value else None


def generate_stage_flag_mapping(
    stage_specs,
) -> dict[str, str]:
    """Return a mapping from CLI flag names to their canonical config key.

    For every stage with a valid ``log_dir``, computes the CLI flag names
    (the canonical ``log_dir`` key itself, plus any ``dir_aliases``) and
    maps each one to the single canonical config key it writes to. Multiple
    stages may declare the same canonical key; their flag names are simply
    merged, since they all write to the same place.

    Args:
        stage_specs: All declared stages of one or more systems.

    Returns:
        A dict mapping each unique CLI flag name to the single canonical
        config key (``StageSpec.log_dir``) it writes to. A canonical key and
        its aliases all map to the SAME canonical key string - callers must
        use this value (not the flag name) as the config key/argparse
        destination, so an alias and its canonical name always write to the
        same place.

    Raises:
        StageContractError: A flag name would be derived from two different
            canonical keys.
    """
    flag_name_to_canonical: dict[str, str] = {}

    for spec in stage_specs:
        if spec.log_dir is None:
            continue

        canonical_key = spec.log_dir
        location_keys = list(spec.dir_aliases) + [canonical_key]

        for key in location_keys:
            flag_name = key.replace(".", "_")

            if flag_name in flag_name_to_canonical:
                existing_canonical = flag_name_to_canonical[flag_name]
                if existing_canonical != canonical_key:
                    raise StageContractError(
                        f"CLI flag name collision: flag {flag_name!r} "
                        "would be derived from "
                        f"both canonical key {canonical_key!r} "
                        f"(via StageSpec name={spec.name!r}) "
                        f"and already-defined canonical key {existing_canonical!r}"
                    )
            else:
                flag_name_to_canonical[flag_name] = canonical_key

    return flag_name_to_canonical


__all__ = [
    "StageContractError",
    "StageSpec",
    "check_stage_contract",
    "roles",
    "resolve_stage_log_dir",
    "stage_names",
    "generate_stage_flag_mapping",
]
