"""Recipe routes and effective config checks without launching training."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from espnet2.bin.rl_train import get_parser, launch_command
from espnet2.rl.config import ESPnetRLConfig

ROOT = Path(__file__).resolve().parents[3]


def async_config(tmp_path):
    """A disaggregated recipe yaml for the stage scripts to forward."""
    config = ESPnetRLConfig(
        adapter_factory="unused:factory",
        exporter="unused:exporter",
        sglang_engine="unused:Engine",
        execution_mode="disagg_async",
        prompts_per_step=32,
        group_size=8,
        steps=5,
        warmup_steps=1,
        reference_device="cpu",
        manifest="train32.jsonl",
        train_gpus="0,1,2,3,4,5,6,7",
        rollout_gpus="0,1,2,3,4,5,6,7",
    )
    path = tmp_path / "disagg_async.yaml"
    path.write_text(yaml.safe_dump(config.to_dict()))
    return path


def test_shipped_one_and_two_gpu_owsm_recipes_declare_their_devices(
    tmp_path, monkeypatch
):
    """The two new recipes carry the same geometry the launcher reads back."""
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    conf = ROOT / "egs2" / "owsm_v4" / "s2t1" / "conf"
    single = ESPnetRLConfig.load(conf / "rl_miles_wer_1gpu.yaml")
    assert (single.execution_mode, single.train_gpus, single.rollout_gpus) == (
        "sync",
        "0",
        "0",
    )
    assert single.train_ranks == 1 and single.rollout_replicas == 1
    assert single.collocated is True
    assert (single.prompts_per_step, single.group_size) == (32, 8)
    args = get_parser().parse_args(["--config", str(conf / "rl_miles_wer_1gpu.yaml")])
    command, environment = launch_command(args, python="pinned-python")
    assert command[:3] == ["pinned-python", "-m", "espnet2.bin.rl_train"]
    assert "torch.distributed.run" not in command
    assert environment.get("CUDA_VISIBLE_DEVICES") == os.environ.get(
        "CUDA_VISIBLE_DEVICES"
    )
    pair = ESPnetRLConfig.load(conf / "rl_miles_wer_2gpu_async.yaml")
    assert (pair.execution_mode, pair.train_gpus, pair.rollout_gpus) == (
        "disagg_async",
        "0",
        "1",
    )
    assert pair.train_ranks == 1 and pair.rollout_replicas == 1
    assert pair.collocated is False
    assert (pair.prompts_per_step, pair.group_size) == (32, 8)
    selectors = [
        "--config",
        str(conf / "rl_miles_wer_2gpu_async.yaml"),
        "--ray-address",
        "ray-address",
        "--train-node",
        "train-node",
        "--rollout-node",
        "rollout-node",
    ]
    args = get_parser().parse_args(selectors + ["--data-admission", "audit.json"])
    assert launch_command(args, python="pinned-python")[0][:3] == [
        "pinned-python",
        "-m",
        "espnet2.bin.rl_train",
    ]
    # An admission receipt is optional for both launchers; the Ray selectors
    # are not.
    assert launch_command(get_parser().parse_args(selectors), python="pinned-python")[
        0
    ][:3] == ["pinned-python", "-m", "espnet2.bin.rl_train"]
    for dropped in ("--ray-address", "--train-node", "--rollout-node"):
        trimmed = list(selectors)
        index = trimmed.index(dropped)
        del trimmed[index : index + 2]
        with pytest.raises(ValueError, match=dropped.lstrip("-")):
            launch_command(get_parser().parse_args(trimmed), python="pinned-python")


def mock_python(tmp_path):
    path = tmp_path / "python-route"
    path.write_text(
        "#!" + sys.executable + "\n"
        "import json,os,sys\n"
        "from pathlib import Path\n"
        "with Path(os.environ['ROUTE_LOG']).open('a') as f: "
        "f.write(json.dumps(sys.argv[1:])+'\\n')\n"
        "if 'espnet2.s2t.rl.recipe' in sys.argv: "
        "print(os.environ['GENERATED_CONFIG'])\n"
    )
    path.chmod(0o755)
    return path


def test_owsm_recipe_route_keeps_template_step_budget(tmp_path):
    command_python = mock_python(tmp_path)
    config = async_config(tmp_path)
    for index, relative in enumerate(("egs2/owsm_v4/s2t1/rl.sh",)):
        log = tmp_path / f"route{index}.jsonl"
        env = {
            **os.environ,
            "PYTHON": str(command_python),
            "ROUTE_LOG": str(log),
            "GENERATED_CONFIG": str(config),
        }
        subprocess.run(
            [
                "bash",
                str(ROOT / relative),
                "--config",
                str(config),
                "--manifest",
                "train32.jsonl",
                "--eval-manifest",
                "heldout.jsonl",
                "--data-admission",
                "audit.json",
                "--train-config",
                "native.yaml",
                "--checkpoint",
                "native.pt",
                "--work-dir",
                str(tmp_path / f"work{index}"),
                "--ray-address",
                "ray-address",
                "--train-node",
                "train-node",
                "--rollout-node",
                "rollout-node",
            ],
            env=env,
            check=True,
        )
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        assert calls[0][:2] == ["-m", "espnet2.s2t.rl.recipe"]
        assert "--steps" not in calls[0]
        assert calls[1][:2] == ["-m", "espnet2.bin.rl_train"]
        assert calls[2][:2] == ["-m", "espnet2.bin.rl_train"]
        assert calls[2][calls[2].index("--rollout-node") + 1] == "rollout-node"


@pytest.mark.parametrize(
    "path",
    sorted(ROOT.glob("egs2/*/*/conf/**/rl*.yaml")),
    ids=lambda path: str(path.relative_to(ROOT / "egs2")),
)
def test_every_shipped_recipe_names_an_existing_engine_and_reward(path):
    from espnet2.rl.rewards import get_reward
    from espnet2.rl.rollout.engine import engine_class

    config = ESPnetRLConfig.load(path)
    engine_class(config)
    get_reward(config.reward_function)
