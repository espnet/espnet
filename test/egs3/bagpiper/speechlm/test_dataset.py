import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import soundfile as sf
from hydra.utils import instantiate
from omegaconf import OmegaConf

from egs3.bagpiper.speechlm.dataset import Dataset, DatasetBuilder
from egs3.bagpiper.speechlm.dataset.builder import build_request_manifest
from espnet3.contract.inference import load_inference_contract
from espnet3.systems.base.inference_runner import InferenceRunner
from espnet3.systems.speechlm.system import SpeechLMSystem
from espnet3.utils.config_utils import load_and_merge_config


@pytest.fixture(autouse=True)
def reset_parallel_config(monkeypatch):
    """Keep runner tests independent of the process-global parallel config."""
    monkeypatch.setattr("espnet3.parallel.parallel.parallel_config", None)


def write_split(directory, samples, rows):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "valid.json"
    manifest.write_text(
        json.dumps(
            {
                "samples": samples,
                "data_entry": [
                    {
                        "name": "dialogue",
                        "reader": "dialogue",
                        "path": "dialogues.jsonl",
                    }
                ],
            }
        )
    )
    (directory / "dialogues.jsonl").write_text(
        "".join(
            json.dumps({"example_id": key, "messages": turns}) + "\n"
            for key, turns in rows
        )
    )
    return manifest


def test_recipe_inference_runs_without_espnet2(tmp_path):
    """Run the recipe builder/dataset, native system, runner and SCP writer."""
    recipe = Path(__file__).resolve().parents[4] / "egs3/bagpiper/speechlm"
    sf.write(tmp_path / "speech.wav", np.zeros(160, dtype=np.float32), 16000)
    rows = [
        ("request", [["user", "audio", "speech.wav"], ["user", "text", "Describe"]])
    ]
    source_manifest = write_split(tmp_path, ["request"], rows)
    request_manifest = build_request_manifest(
        source_manifest, "understand", tmp_path / "valid_requests.jsonl"
    )
    # Keep model loading offline. Exercise Hydra construction and the real contract.
    (tmp_path / "fixture_backend.py").write_text(
        "class Backend:\n"
        "    def __init__(self, device, **kwargs): pass\n"
        "    def __call__(self, prompt, speech):\n"
        "        return {'text': f'{prompt} {speech.rate}'}\n",
        encoding="utf-8",
    )
    config = load_and_merge_config(recipe / "conf/inference.yaml", "inference.yaml")
    config.model._target_ = "fixture_backend.Backend"
    config.dataset.test[0].data_src_args.manifest = str(request_manifest)
    config.recipe_dir = str(tmp_path)
    config.exp_dir = str(tmp_path / "exp")
    config.inference_dir = str(tmp_path / "results")
    config_path = tmp_path / "inference.yaml"
    OmegaConf.save(config, config_path)

    # A fresh interpreter ensures a previously collected test cannot supply
    # cached ESPnet2 modules. Blocking the package reproduces its removal.
    # ``infer`` normally configures Dask before dispatching. Keep this
    # regression independent of an optional Dask service while still using
    # the real provider, dataset, runner and SCP writer in its local mode.
    command = [
        sys.executable,
        "-c",
        "import sys; sys.modules['espnet2'] = None; "
        "sys.modules['dask'] = None; sys.modules['dask_jobqueue'] = None; "
        "sys.modules['dask_cuda'] = None; import omegaconf; "
        "import espnet3.systems.base.inference as inference; "
        "inference.set_parallel = lambda config: None; "
        "inference.infer(omegaconf.OmegaConf.load(sys.argv[1]))",
        str(config_path),
    ]
    pythonpath = os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")])
    subprocess.run(command, check=True, env={**os.environ, "PYTHONPATH": pythonpath})
    output = tmp_path / "results/valid/text.scp"
    assert output.read_text(encoding="utf-8") == "request Describe 16000\n"


def test_rerunning_inference_replaces_output_for_the_same_ids(tmp_path):
    config = load_and_merge_config(
        Path(__file__).resolve().parents[4]
        / "egs3/bagpiper/speechlm/conf/inference.yaml",
        "inference.yaml",
    )
    model = Mock(side_effect=[{"text": "first"}, {"text": "second"}])
    provider = Mock()
    provider.build_env_local.return_value = {
        "dataset": [{"utt_id": "one", "prompt": "question"}],
        "model": model,
        "input_key": "prompt",
        "inference_contract": {
            "inputs": {"prompt": {"kind": "text"}},
            "outputs": {"text": {"kind": "text"}},
        },
    }
    for expected in ("first", "second"):
        runner = instantiate(config.runner, provider=provider, output_dir=tmp_path)
        assert runner([0])
        assert (tmp_path / "text.scp").read_text() == f"one {expected}\n"


def test_audio_understanding_preserves_order_and_hides_answers(tmp_path):
    question = [["user", "audio", "clip.wav"], ["user", "text", "What was said?"]]
    answer = [["assistant", "text", "private answer"], ["user", "text", "next turn"]]
    source = write_split(
        tmp_path,
        ["b", "a"],
        [
            ("outside", []),
            ("a", [["system", "text", "Listen first."], *question, *answer]),
            ("b", question),
        ],
    )
    built = build_request_manifest(source, "understand", tmp_path / "requests.jsonl")
    data = Dataset(built, "understand")
    assert len(data) == 2
    first = {
        "utt_id": "b",
        "prompt": "What was said?",
        "speech": str((tmp_path / "clip.wav").resolve()),
    }
    assert data[0] == first
    assert data[1] == {**first, "utt_id": "a", "system": "Listen first."}


def test_audio_generation_does_not_read_target_waveform(tmp_path):
    source = write_split(
        tmp_path,
        ["a"],
        [
            (
                "a",
                [
                    ["user", "text", "Make a sound"],
                    ["assistant", "audio", "missing.wav"],
                ],
            )
        ],
    )
    built = build_request_manifest(source, "generate", tmp_path / "requests.jsonl")
    assert Dataset(built, "generate")[0] == {"utt_id": "a", "prompt": "Make a sound"}
    with pytest.raises(ValueError, match="Unexpected understand request turns"):
        build_request_manifest(source, "understand", tmp_path / "bad.jsonl")


def test_incomplete_split_reports_missing_dialogue(tmp_path):
    source = write_split(tmp_path, ["missing"], [])
    with pytest.raises(ValueError, match="Missing 1 dialogue"):
        build_request_manifest(source, "generate", tmp_path / "requests.jsonl")


@pytest.mark.parametrize("bad_turn", [["user", "text"], ["user", "text", 42], None])
def test_malformed_input_turn_names_the_dialogue(tmp_path, bad_turn):
    source = write_split(
        tmp_path,
        ["good", "broken"],
        [("good", [["user", "text", "Listen"]]), ("broken", [bad_turn])],
    )
    with pytest.raises(ValueError, match="Invalid request turn for 'broken'"):
        build_request_manifest(source, "generate", tmp_path / "requests.jsonl")


def test_invalid_id_fails_during_build(tmp_path):
    source = write_split(tmp_path, ["two words"], [])
    with pytest.raises(ValueError, match="two words.*SCP"):
        build_request_manifest(source, "generate", tmp_path / "requests.jsonl")


def test_relative_audio_path_survives_working_directory_change(tmp_path, monkeypatch):
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    monkeypatch.chdir(recipe)
    question = [["user", "audio", "clip.wav"], ["user", "text", "Listen"]]
    source = write_split(Path("."), ["one"], [("one", question)])
    sf.write("clip.wav", np.ones(16, dtype=np.float32), 16000)
    built = build_request_manifest(source, "understand", Path("requests.jsonl"))
    data = Dataset(built, "understand")
    monkeypatch.chdir(tmp_path)
    assert sf.info(data[0]["speech"]).frames == 16


def test_dataset_builder_lifecycle_and_create_dataset_stage(tmp_path, monkeypatch):
    prepared = tmp_path / "data" / "sft" / "prepared"
    builder = DatasetBuilder()
    assert not builder.is_source_prepared(recipe_dir=tmp_path, prepared_dir=prepared)
    assert not builder.is_built(recipe_dir=tmp_path, prepared_dir=prepared)

    # Verify prepare_source downloads prepare_espnet.py and invokes it.
    fake_script = tmp_path / "data" / "tools" / "prepare_espnet.py"

    def fake_download(**kwargs):
        fake_script.parent.mkdir(parents=True, exist_ok=True)
        fake_script.write_text("# stub\n", encoding="utf-8")
        return str(fake_script)

    def fake_run(cmd, check):
        assert check is True
        assert cmd[1] == str(fake_script)
        assert "--partition" in cmd
        write_split(
            prepared / "understanding",
            ["u1"],
            [("u1", [["user", "audio", "u.wav"], ["user", "text", "Describe"]])],
        )
        (prepared / "understanding" / "train.json").write_text("{}")
        write_split(
            prepared / "generation",
            ["g1"],
            [("g1", [["user", "text", "Speak"]])],
        )
        (prepared / "generation" / "train.json").write_text("{}")

    with (
        patch("huggingface_hub.hf_hub_download", side_effect=fake_download) as dl,
        patch("subprocess.run", side_effect=fake_run) as run,
    ):
        builder.prepare_source(recipe_dir=tmp_path, prepared_dir=prepared, max_shards=1)
        assert dl.call_count == 1
        assert run.call_count == 1
        assert "--max-shards" in run.call_args.args[0]

    assert builder.is_source_prepared(recipe_dir=tmp_path, prepared_dir=prepared)
    assert not builder.is_built(recipe_dir=tmp_path, prepared_dir=prepared)

    # Drive build() via SpeechLMSystem.create_dataset()
    recipe_src = Path(__file__).resolve().parents[4] / "egs3/bagpiper/speechlm"
    monkeypatch.setenv("BAGPIPER_PREPARED", str(prepared))
    cfg = load_and_merge_config(
        recipe_src / "conf/training_lora.yaml",
        config_name="training.yaml",
        default_package="egs3.TEMPLATE.speechlm",
    )
    cfg.recipe_dir = str(tmp_path)
    cfg.exp_dir = str(tmp_path / "exp")
    with patch("subprocess.run") as run_again:
        SpeechLMSystem(training_config=cfg).create_dataset()
        run_again.assert_not_called()

    assert builder.is_built(recipe_dir=tmp_path, prepared_dir=prepared)
    u_ds = Dataset(prepared / "understanding" / "valid_requests.jsonl", "understand")
    g_ds = Dataset(prepared / "generation" / "valid_requests.jsonl", "generate")
    assert len(u_ds) == 1 and u_ds[0]["prompt"] == "Describe"
    assert len(g_ds) == 1 and g_ds[0]["prompt"] == "Speak"


def test_dataset_raises_for_missing_manifest(tmp_path):
    with pytest.raises(FileNotFoundError, match="create_dataset"):
        Dataset(tmp_path / "missing.jsonl", "generate")


def test_understanding_config_handles_absent_and_empty_system_turn(tmp_path):
    sf.write(tmp_path / "clip.wav", np.zeros(8, dtype=np.float32), 8000)
    question = [["user", "audio", "clip.wav"], ["user", "text", "Listen"]]
    source = write_split(
        tmp_path,
        ["without", "empty"],
        [("without", question), ("empty", [["system", "text", ""], *question])],
    )
    built = build_request_manifest(source, "understand", tmp_path / "requests.jsonl")
    recipe = Path(__file__).resolve().parents[4] / "egs3/bagpiper/speechlm"
    config = load_and_merge_config(
        recipe / "conf/inference.yaml",
        config_name="inference.yaml",
        default_package="egs3.TEMPLATE.speechlm",
    )
    contract = load_inference_contract(config.contract)
    assert config.batch_size is None
    data = Dataset(built, "understand")
    called = []

    def understand(**inputs):
        called.append(inputs)
        return {"text": "answer"}

    understand.sample_rate = None
    for idx, key in enumerate(("without", "empty")):
        result = InferenceRunner.forward(
            idx,
            data,
            understand,
            input_key=config.input_key,
            inference_contract=contract,
        )
        assert result == {"utt_id": key, "text": "answer"}
    assert "system" not in called[0]
    assert called[1]["system"] == ""
    assert called[0]["speech"].rate == 8000
