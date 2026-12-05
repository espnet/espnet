"""Every declared system, checked the way ``launch()`` uses it.

Two systems were broken here and no test said so. ``ESP2EnhSystem`` forwarded
``training_config``/``inference_config``/``metrics_config`` to ``BaseSystem``,
which takes none of them, so it raised ``TypeError`` however it was built.
``ESP2CLSSystem`` called a ``BaseSystem`` helper that had been renamed, so
seven of its call sites raised ``AttributeError``; its own test module could
not be imported at the time, so none of it ran.

Each system is covered by its own tests, but nothing looked at all of them
together, which is what these do.
"""

import importlib
import inspect
import pkgutil

import pytest
from omegaconf import OmegaConf

import espnet3.systems
from espnet3.contract.stages import roles
from espnet3.systems.base.system import BaseSystem


def _system_classes():
    """Return (name, class) for every system package that declares one."""
    found = []
    for module in pkgutil.iter_modules(espnet3.systems.__path__):
        if not module.ispkg or module.name.startswith(("_", ".")):
            continue
        try:
            imported = importlib.import_module(f"espnet3.systems.{module.name}.system")
        except ImportError as error:  # an optional dependency this run lacks
            found.append(
                pytest.param(
                    module.name,
                    None,
                    marks=pytest.mark.skip(reason=f"{module.name}: {error}"),
                )
            )
            continue
        for _, obj in inspect.getmembers(imported, inspect.isclass):
            if issubclass(obj, BaseSystem) and obj.__module__ == imported.__name__:
                found.append(pytest.param(module.name, obj, id=module.name))
                break
    return found


SYSTEMS = _system_classes()


@pytest.mark.parametrize("name, system_cls", SYSTEMS)
def test_every_system_takes_what_launch_passes(name, system_cls, tmp_path):
    """``launch()`` builds every system with the same four arguments."""
    configs = {
        role: OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
        for role in roles(system_cls)
    }

    system = system_cls(
        configs=configs,
        exp_dir=tmp_path / "exp",
        stages_to_run=["train"],
        resolved_configs=None,
    )

    assert system.exp_dir == tmp_path / "exp"


@pytest.mark.parametrize("name, system_cls", SYSTEMS)
def test_every_system_can_reach_the_helpers_it_calls(name, system_cls, tmp_path):
    """A stage method must not call a ``BaseSystem`` helper that is gone."""
    configs = {
        role: OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
        for role in roles(system_cls)
    }
    system = system_cls(configs=configs, exp_dir=tmp_path / "exp")

    missing = sorted(
        {
            node
            for spec in system_cls.stages
            for node in _called_self_attributes(system_cls, spec.name)
            if not hasattr(system, node)
        }
    )

    assert missing == [], f"{name} calls missing attribute(s): {missing}"


def _called_self_attributes(system_cls, stage):
    """Return the ``self.<name>`` attributes one stage method reads."""
    import ast
    import textwrap

    method = getattr(system_cls, stage, None)
    if method is None or not hasattr(method, "__code__"):
        return set()
    try:
        source = textwrap.dedent(inspect.getsource(method))
    except OSError:
        return set()
    tree = ast.parse(source)
    return {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    }
