"""Check the stage layout and README commands of every shipped ESPnet3 recipe."""

import logging
import re
import runpy
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from espnet3.contract.stages import roles, stage_names, stage_spec
from espnet3.systems.launch import default_conf_package, launch
from espnet3.utils.config_utils import load_and_merge_config, load_default_config
from espnet3.utils.publication_utils import _resolve_result_paths
from espnet3.utils.stage_configs import resolve_stage_configs

_EGS3 = Path(__file__).resolve().parents[2] / "egs3"
_RECIPES = sorted(_EGS3.glob("*/*/run.py"))
_each_recipe = pytest.mark.parametrize(
    "entrypoint",
    _RECIPES,
    ids=[str(path.parent.relative_to(_EGS3)) for path in _RECIPES],
)
_BASH = shutil.which("bash")

# These READMEs repeat a `train` command to continue an interrupted training.
_RETRIES_TRAINING = {"bagpiper/speechlm"}

# Shell functions that print the exported variables and the arguments of
# `python run.py`, and run nothing.
_RECORD_COMMANDS = r"""
python() {
  local name
  for name in $(compgen -e); do printf '%s\0' "$name=${!name}"; done
  printf '%s\0' -- "$@" $'\n'
}
python3() { python "$@"; }
srun() { while [ $# -gt 0 ] && [[ $1 != python* ]]; do shift; done; "$@"; }
seq() { local i; for ((i = $1; i <= ${2:-$1}; i++)); do echo "$i"; done; }
source() { :; }; cd() { :; }; set() { :; }; exit() { :; }
"""


@contextmanager
def _migration_hint(recipe):
    """Name the recipe and the migration guide in any failure."""
    try:
        yield
    except Exception as e:
        pytest.fail(
            f"egs3/{recipe} does not follow the stage directory layout.\n"
            f"{type(e).__name__}: {e}\n"
            "How to fix it: section 7 of doc/espnet3/stages_migration.md",
            pytrace=False,
        )


def _load_entrypoint(entrypoint, monkeypatch):
    """Return the system, config package and parser that ``run.py`` launches."""
    calls = []

    def record_launch(system, *, conf_package=None, parser=None):
        calls.append((system, conf_package or default_conf_package(system), parser))

    with monkeypatch.context() as patch:
        patch.setattr("espnet3.systems.launch.launch", record_launch)
        runpy.run_path(str(entrypoint), run_name="__main__")
    [call] = calls
    return call


def _readme_commands(readme, cwd):
    """Return the ``run.py`` calls in the README's bash blocks, in order.

    Each one is a pair of its environment variables and its arguments.

    Restricted bash expands variables and loops. With an empty ``PATH`` it
    cannot run any other program.
    """
    blocks = re.findall(
        r"^ *```(?:bash|sh|shell)\n(.*?)^ *```", readme.read_text(), re.M | re.S
    )
    # `<name>` stands for a value that the user fills in.
    script = re.sub(r"<([\w/ .-]+)>", r"X\1X", "\n".join(blocks))
    result = subprocess.run(
        [_BASH, "--noprofile", "--norc", "-r", "-c", _RECORD_COMMANDS + script],
        cwd=cwd,
        env={"PATH": ""},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20,
    )
    commands = []
    for record in result.stdout.split("\n\0"):
        variables, _, argv = record.partition("--\0")
        if argv.startswith("run.py\0"):
            env = dict(item.split("=", 1) for item in variables.split("\0")[:-1])
            for name in ("PATH", "PWD", "OLDPWD", "SHLVL", "_"):
                env.pop(name, None)
            commands.append((env, argv.split("\0")[1:-1]))
    written = len(re.findall(r"^[^#\n]*\bpython3? run\.py", script, re.M))
    assert len(commands) >= written, (
        f"read only {len(commands)} of the {written} run.py commands in README.md: "
        f"{result.stderr}"
    )
    return commands


def _load_recipe_configs(conf, role, package):
    default = f"{role}.yaml"
    path = conf / default
    variants = sorted(
        file
        for directory in (conf, conf / "tuning")
        for file in directory.glob(f"{role}*.yaml")
        if file != path
    )
    if path.is_file():
        variants.insert(0, path)
    if not variants:
        return [(f"template:{default}", load_default_config(default, package))]
    configs = [
        (
            str(file.relative_to(conf)),
            load_and_merge_config(file, default, package, resolve=False),
        )
        for file in variants
    ]
    # A top-level `???` marks a base file that another variant completes.
    return [
        (name, config)
        for name, config in configs
        if not any(OmegaConf.is_missing(config, key) for key in config)
    ]


def _check_paths(resolved, context):
    exp_dir = Path(resolved["train"].exp_dir) if "train" in resolved else None
    if "infer" in resolved and exp_dir is not None:
        assert Path(resolved["infer"].inference_dir).parent == exp_dir, context
    if "measure" in resolved and "infer" in resolved:
        assert Path(resolved["measure"].metrics_dir).parent == Path(
            resolved["infer"].inference_dir
        ), context
    if "pack_model" in resolved:
        pack = resolved["pack_model"].pack_model
        assert not Path(pack.meta_dir).is_relative_to(pack.out_dir), context
        if exp_dir is not None:
            assert Path(pack.out_dir).parent == exp_dir, context
            assert exp_dir in Path(pack.meta_dir).parents, context


def _check_stage_tree(entrypoint, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # These recipes require a corpus path during config resolution.
    monkeypatch.setenv("URGENT25_ROOT", str(tmp_path / "urgent25"))
    monkeypatch.setenv("FISHER_CACHE", str(tmp_path / "fisher"))
    system, package, _ = _load_entrypoint(entrypoint, monkeypatch)
    supported = set(stage_names(system))
    stage_dirs = {
        "create_dataset": "data_dir",
        "train": "exp_dir",
        "infer": "inference_dir",
        "measure": "metrics_dir",
        "pack_model": "pack_model.meta_dir",
        "upload_model": "pack_model.meta_dir",
    }
    for stage, key in stage_dirs.items():
        if stage in supported:
            assert stage_spec(system, stage).log_dir == key, stage

    known_roles = ("training", "inference", "metrics", "publication")
    conf = entrypoint.parent / "conf"
    variants = {
        role: _load_recipe_configs(conf, role, package)
        for role in known_roles
        if role in roles(system)
    }
    defaults = {role: options[0][1] for role, options in variants.items()}
    requested = [
        stage
        for stage in ("create_dataset", "train", "infer", "measure", "pack_model")
        if stage in supported
    ]
    if "train" in requested:
        training = OmegaConf.create(
            OmegaConf.to_container(defaults["training"], resolve=False)
        )
        training.exp_dir = str(tmp_path / "experiments" / "yaml-run")
        configured = {**defaults, "training": training}
        resolved, _, _ = resolve_stage_configs(system, requested, configured, {})
        assert resolved["train"].exp_dir == training.exp_dir
        _check_paths(resolved, "custom exp_dir in the training config")

        cli_exp_dir = str(tmp_path / "experiments" / "cli-run")
        resolved, _, _ = resolve_stage_configs(
            system, requested, configured, {"exp_dir": cli_exp_dir}
        )
        assert resolved["train"].exp_dir == cli_exp_dir
        _check_paths(resolved, "custom --exp-dir")

    data_path = str(tmp_path / "data" / "data_v1")
    for role, options in variants.items():
        for name, config in options:
            configs = {**defaults, role: config}
            resolved, _, _ = resolve_stage_configs(system, requested, configs, {})
            context = f"{role} {name}"
            _check_paths(resolved, context)
            if "create_dataset" in resolved and "train" in resolved:
                separate, _, _ = resolve_stage_configs(
                    system, requested, configs, {"data_dir": data_path}
                )
                exp_dir = Path(resolved["train"].exp_dir)
                assert separate["create_dataset"].data_dir == data_path, context
                assert separate["train"].data_dir == data_path, context
                assert Path(separate["train"].exp_dir) == exp_dir, context
                assert not exp_dir.is_relative_to(resolved["train"].data_dir), context
                _check_paths(separate, context)


@pytest.mark.execution_timeout(30.0)  # Some recipes ship many config variants.
@_each_recipe
def test_recipe_uses_the_stage_tree(entrypoint, tmp_path, monkeypatch):
    """Resolve each config variant through the recipe's registered system."""
    with _migration_hint(entrypoint.parent.relative_to(_EGS3)):
        _check_stage_tree(entrypoint, tmp_path, monkeypatch)


def _check_readme(entrypoint, tmp_path, monkeypatch):
    tmp_path = tmp_path.resolve()  # As in the shell's $PWD.
    recipe = entrypoint.parent.relative_to(_EGS3).as_posix()
    system, package, parser = _load_entrypoint(entrypoint, monkeypatch)
    shutil.copytree(entrypoint.parent / "conf", tmp_path / "conf")
    commands = _readme_commands(entrypoint.parent / "README.md", tmp_path)
    published = []

    def measure(self):
        metrics_dir = Path(self.metrics_config.metrics_dir)
        (metrics_dir / "metrics.json").write_text("{}")

    def pack_model(self):
        published.append(_resolve_result_paths(self.publication_config))

    bodies = {"measure": measure, "pack_model": pack_model}
    for stage in stage_names(system):
        monkeypatch.setattr(system, stage, bodies.get(stage, lambda self: None))

    for env, argv in commands:
        if recipe in _RETRIES_TRAINING and "train" in argv:
            for marker in tmp_path.rglob("train.done"):
                marker.unlink()
        scored = any(tmp_path.rglob("metrics.json"))
        published.clear()
        try:
            with monkeypatch.context() as patch:
                for name, value in env.items():
                    path = Path(value)
                    if path.is_absolute() and not path.is_relative_to(tmp_path):
                        # Keep example paths such as /path/to/corpus in tmp_path.
                        value = str(tmp_path / "root" / value.lstrip("/"))
                    patch.setenv(name, value)
                launch(system, conf_package=package, argv=argv, parser=parser)
        except (Exception, SystemExit) as e:
            raise AssertionError(
                "this README command fails after the commands before it:\n"
                f"  python run.py {' '.join(argv)}\n{type(e).__name__}: {e}"
            ) from e
        if published and (scored or "measure" in argv):
            assert published[0], (
                "pack_model publishes no scores although the README runs measure "
                "first; set pack_model.results in the publication config:\n"
                f"  python run.py {' '.join(argv)}"
            )


@pytest.mark.skipif(_BASH is None, reason="bash reads the README commands")
@pytest.mark.execution_timeout(60.0)
@_each_recipe
def test_readme_commands_run_in_order(entrypoint, tmp_path, monkeypatch):
    """Run the README commands through ``launch`` with empty stage bodies."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("URGENT25_ROOT", str(tmp_path / "urgent25"))
    monkeypatch.setenv("FISHER_CACHE", str(tmp_path / "fisher"))
    monkeypatch.setenv("ESPNET3_RUN_START", "0")  # launch() changes it.
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    try:
        with _migration_hint(entrypoint.parent.relative_to(_EGS3)):
            _check_readme(entrypoint, tmp_path, monkeypatch)
    finally:
        for handler in set(root.handlers) - set(handlers):
            handler.close()
        root.handlers[:] = handlers
        root.setLevel(level)


@pytest.mark.parametrize(
    "config",
    sorted(_EGS3.glob("[!T]*/*/conf/publication*.yaml")),
    ids=lambda path: str(path.relative_to(_EGS3)),
)
def test_publication_config_selects_results(config):
    """Require an explicit choice, as the default publishes no scores."""
    pack_model = OmegaConf.load(config).get("pack_model") or {}
    with _migration_hint(config.parent.parent.relative_to(_EGS3)):
        assert "results" in pack_model, (
            f"{config.name} does not set pack_model.results; list the metrics "
            "directories to publish, or set [] to publish no scores"
        )
