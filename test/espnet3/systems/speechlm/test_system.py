import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from espnet3.contract.kinds.audio import Audio
from espnet3.contract.stages import stage_names
from espnet3.publication import InferenceModel
from espnet3.systems.speechlm.src.inference import PAPER_DECODING, LocalBagpiper
from espnet3.systems.speechlm.system import SpeechLMSystem
from espnet3.utils.config_utils import load_and_merge_config
from espnet3.utils.stage_configs import resolve_stage_configs, snapshot_config
from espnet3.utils.stages_utils import run_stages


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("train one.json", "train-two.json"):
        (tmp_path / name).touch()
    for name in ("a", "b", "valid"):
        (tmp_path / f"stats_dialogue_{name}.jsonl").write_text('{"utt": 12}\n')
    speechlm_config = tmp_path / "model config.yaml"
    speechlm_config.write_text("job_type: speechlm\n")
    return OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "stats_dir": str(tmp_path),
            "speechlm_config": str(speechlm_config),
            "num_device": 2,
            "stats_num_workers": 3,
            "train_unregistered_specifier": [
                "dialogue:a:train one.json",
                "dialogue:b:train-two.json:0.5",
            ],
            "valid_registered_specifier": ["dialogue:valid"],
            "wandb_mode": "disabled",
            "save_loader_state": True,
        }
    )


def test_stage_order():
    assert stage_names(SpeechLMSystem) == [
        "create_dataset",
        "collect_stats",
        "train",
        "infer",
        "measure",
        "pack_model",
        "upload_model",
    ]


def test_collect_stats(config):
    with patch("subprocess.run", autospec=True) as run:
        SpeechLMSystem(training_config=config).collect_stats()
    run.assert_called_once_with(
        [
            sys.executable,
            "-m",
            "espnet3.bin.main",
            "speechlm",
            "prepare-length-stats",
            "--output-dir",
            config.stats_dir,
            "--num-workers",
            "3",
            "--train-config",
            config.speechlm_config,
            "--train-unregistered-specifier",
            "dialogue:a:train one.json",
            "--train-unregistered-specifier",
            "dialogue:b:train-two.json:0.5",
            "--valid-registered-specifier",
            "dialogue:valid",
        ],
        check=True,
    )


def test_train_snapshot_preserves_native_config_and_restores_parent(config):
    exp_dir = Path(config.exp_dir)
    native_yaml = exp_dir / "train.yaml"
    native_yaml.parent.mkdir()
    native_yaml.write_text("job_type: speechlm\n", encoding="utf-8")
    configs = {"training": config}
    stages, keys, _ = resolve_stage_configs(SpeechLMSystem, ["train"], configs, {})
    system = SpeechLMSystem(configs=configs, resolved_configs=(stages, keys))
    with patch("subprocess.run", autospec=True) as run:
        run_stages(system, ["train"])
        assert run.call_args.args[0][2] == "torch.distributed.run"
    assert native_yaml.read_text(encoding="utf-8") == "job_type: speechlm\n"
    assert (exp_dir / "train_stage.yaml").is_file()
    assert (exp_dir / "train.done").is_file()
    with pytest.raises(RuntimeError, match="completed stage node"):
        run_stages(system, ["train"])
    inference = OmegaConf.create({"inference_dir": "${exp_dir}/infer_trial"})
    resolved, _, _ = resolve_stage_configs(
        SpeechLMSystem, ["infer"], {"inference": inference}, {"exp_dir": str(exp_dir)}
    )
    assert Path(resolved["infer"].inference_dir) == exp_dir / "infer_trial"
    assert resolved["infer"].speechlm_config == config.speechlm_config


@pytest.mark.parametrize("num_device,save_state", [(1, False), (2, True)])
def test_train(config, tmp_path, monkeypatch, num_device, save_state):
    config.num_device = num_device
    config.save_loader_state = save_state
    if save_state:
        weights = tmp_path / "base.pt"
        weights.touch()
        config.resume_path = str(weights)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    with patch("subprocess.run", autospec=True) as run:
        SpeechLMSystem(training_config=config).train()
    run.assert_called_once()
    args = run.call_args.args[0]
    assert args[:10] == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(num_device),
        "--module",
        "espnet3.bin.main",
        "speechlm",
        "train",
    ]
    assert args[10:] == [
        "--output-dir",
        config.exp_dir,
        "--stats-dir",
        config.stats_dir,
        "--wandb-mode",
        "disabled",
        "--train-config",
        config.speechlm_config,
        "--train-unregistered-specifier",
        "dialogue:a:train one.json",
        "--train-unregistered-specifier",
        "dialogue:b:train-two.json:0.5",
        "--valid-registered-specifier",
        "dialogue:valid",
    ] + (["--resume-path", str(weights), "--save-loader-state"] if save_state else [])
    assert run.call_args.kwargs["env"]["PYTHONHASHSEED"] == "0"
    assert run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "3,5"
    assert run.call_args.kwargs["check"] is True


@pytest.mark.parametrize(
    "stage,key,value,message",
    [
        ("train", "valid_registered_specifier", [], "valid data specifier"),
        ("collect_stats", "stats_num_workers", 0, "stats_num_workers"),
        ("train", "num_device", 0, "num_device"),
        ("train", "train_unregistered_specifier", "data", "list of nonempty"),
        ("train", "valid_registered_specifier", ["dialogue:valid:nan"], "factor"),
        ("collect_stats", "valid_registered_specifier", ["dialogue:a/b"], "name"),
    ],
)
def test_invalid_config_fails_before_launch(config, stage, key, value, message):
    config[key] = value
    with patch("subprocess.run", autospec=True) as run:
        with pytest.raises(ValueError, match=message):
            getattr(SpeechLMSystem(training_config=config), stage)()
        run.assert_not_called()


@pytest.mark.parametrize("stage", ["train", "collect_stats"])
def test_child_failure_propagates(config, stage):
    failure = subprocess.CalledProcessError(1, "speechlm")
    with patch("subprocess.run", side_effect=failure):
        with pytest.raises(subprocess.CalledProcessError) as error:
            getattr(SpeechLMSystem(training_config=config), stage)()
    assert error.value is failure


def test_training_requires_usable_stats(config, tmp_path):
    stats = tmp_path / "stats_dialogue_b.jsonl"
    stats.write_text("")
    with patch("subprocess.run", autospec=True) as run:
        for remove in (False, True):
            if remove:
                stats.unlink()
            with pytest.raises(FileNotFoundError, match=stats.name):
                SpeechLMSystem(training_config=config).train()
        run.assert_not_called()


def test_shared_stats_require_the_same_source(config):
    config.valid_unregistered_specifier = ["dialogue:a:train one.json:2"]
    with patch("subprocess.run", autospec=True) as run:
        SpeechLMSystem(training_config=config).collect_stats()
        run.assert_called_once()
        config.valid_unregistered_specifier = ["dialogue:a:train-two.json"]
        with pytest.raises(ValueError, match="Conflicting SpeechLM datasets"):
            SpeechLMSystem(training_config=config).collect_stats()
        run.assert_called_once()


def test_split_dataset_name_cannot_alias_different_manifests(config):
    config.train_unregistered_specifier = [
        "dialogue:a:train one.json",
        "text_only:a:train one.json",
    ]
    with patch("subprocess.run", autospec=True) as run:
        SpeechLMSystem(training_config=config).collect_stats()
        run.assert_called_once()
        config.train_unregistered_specifier = [
            "dialogue:a:train one.json",
            "text_only:a:train-two.json",
        ]
        with pytest.raises(ValueError, match="Conflicting SpeechLM datasets"):
            SpeechLMSystem(training_config=config).collect_stats()
        run.assert_called_once()


def test_missing_manifest_fails_before_launch(config):
    config.train_unregistered_specifier = ["dialogue:a:missing.json"]
    with patch("subprocess.run", autospec=True) as run:
        with pytest.raises(FileNotFoundError, match="missing.json"):
            SpeechLMSystem(training_config=config).train()
        run.assert_not_called()


def test_fine_tuning_requires_weights_or_a_completed_checkpoint(config, tmp_path):
    config.require_checkpoint = True
    incomplete = tmp_path / "exp/checkpoints/step_10"
    incomplete.mkdir(parents=True)
    system = SpeechLMSystem(training_config=config)
    with patch("subprocess.run", autospec=True) as run:
        with pytest.raises(ValueError, match="Set resume_path"):
            system.train()
        run.assert_not_called()
        config.resume_path = str(incomplete)
        with pytest.raises(ValueError, match="Incomplete distributed checkpoint"):
            system.train()
        run.assert_not_called()
        config.resume_path = str(tmp_path / "initial.pt")
        (tmp_path / "initial.pt").touch()
        system.train()
        assert "--resume-path" in run.call_args.args[0]
        (incomplete / ".metadata").touch()
        system.train()
        assert "--resume-path" not in run.call_args.args[0]


def test_fine_tuning_recognizes_pp_and_deepspeed_checkpoints(config, tmp_path):
    config.require_checkpoint = True
    initial = tmp_path / "initial.pt"
    initial.touch()
    config.resume_path = str(initial)

    # Pipeline-parallel Titan requires all pp_XX_YY stages to have .metadata.
    (tmp_path / "model config.yaml").write_text(
        "job_type: speechlm\ntrainer:\n  type: titan\n  titan_config:\n"
        "    pp_degree: 2\n"
    )
    pp_step = tmp_path / "exp/checkpoints/step_5"
    (pp_step / "pp_00_02").mkdir(parents=True)
    (pp_step / "pp_01_02").mkdir(parents=True)
    (pp_step / "pp_00_02/.metadata").touch()
    system = SpeechLMSystem(training_config=config)
    with patch("subprocess.run", autospec=True) as run:
        system.train()
        assert "--resume-path" in run.call_args.args[0]
        (pp_step / "pp_01_02/.metadata").touch()
        system.train()
        assert "--resume-path" not in run.call_args.args[0]

    # DeepSpeed marks a completed step directory with a ``latest`` file.
    (tmp_path / "model config.yaml").write_text(
        "job_type: speechlm\ntrainer:\n  type: deepspeed\n"
    )
    ds_step = tmp_path / "exp/checkpoints/step_8"
    ds_step.mkdir(parents=True)
    with patch("subprocess.run", autospec=True) as run:
        system.train()
        assert "--resume-path" in run.call_args.args[0]
        (ds_step / "latest").write_text("global_step8\n")
        system.train()
        assert "--resume-path" not in run.call_args.args[0]


@pytest.mark.parametrize(
    ("infer_yaml", "sample", "model_reply", "expected_text"),
    [
        (
            "inference.yaml",
            {
                "prompt": "What do you hear?",
                "speech": Audio(np.zeros(160, dtype=np.float32), 16000),
            },
            [["assistant", "text", ["A quiet room"]]],
            "A quiet room",
        ),
        (
            "inference_generation.yaml",
            {"prompt": "Say hello"},
            [
                ["assistant", "text", ["Hello"]],
                [
                    "assistant",
                    "audio",
                    (torch.tensor([[[0.1, -0.1, 0.2]]]), torch.tensor([3]), 16000),
                ],
            ],
            "Hello",
        ),
    ],
)
def test_pack_model_and_load_with_inference_model(
    tmp_path, monkeypatch, infer_yaml, sample, model_reply, expected_text
):
    """Verify pack_model -> InferenceModel.from_packed with trust_user_code."""
    repo_root = Path(__file__).resolve().parents[4]
    recipe_src = repo_root / "egs3/bagpiper/speechlm"
    recipe_dir = tmp_path / "recipe"
    exp_dir = recipe_dir / "exp" / "bagpiper_lora"
    exp_dir.mkdir(parents=True)
    (exp_dir / "model.pt").write_bytes(b"weights")
    (exp_dir / "train.yaml").write_text("job_type: speechlm\n", encoding="utf-8")
    (exp_dir / "inference_text.yaml").write_text("dtype: bfloat16\n", encoding="utf-8")
    (exp_dir / "inference_audio.yaml").write_text("dtype: bfloat16\n", encoding="utf-8")
    # Excluded training/eval artifacts must not be copied into the model bundle.
    for excluded_dir in ("checkpoints", "loader_state", "wandb", "understanding"):
        (exp_dir / excluded_dir).mkdir()
        (exp_dir / excluded_dir / "junk.bin").write_bytes(b"x")
    (exp_dir / "train.log").write_text("log\n", encoding="utf-8")

    monkeypatch.chdir(recipe_dir)
    monkeypatch.setenv("BAGPIPER_MODEL", str(exp_dir))

    training_cfg = load_and_merge_config(
        recipe_src / "conf/training_lora.yaml",
        config_name="training.yaml",
        default_package="egs3.TEMPLATE.speechlm",
        resolve=False,
    )
    inference_cfg = load_and_merge_config(
        recipe_src / "conf" / infer_yaml,
        config_name="inference.yaml",
        default_package="egs3.TEMPLATE.speechlm",
        resolve=False,
    )
    publication_cfg = load_and_merge_config(
        recipe_src / "conf/publication.yaml",
        config_name="publication.yaml",
        default_package="egs3.TEMPLATE.speechlm",
        resolve=False,
    )
    configs = {
        "training": training_cfg,
        "inference": inference_cfg,
        "publication": publication_cfg,
    }
    training_stages, training_keys, _ = resolve_stage_configs(
        SpeechLMSystem, ["train"], {"training": training_cfg}, {}
    )
    snapshot_config(
        exp_dir,
        "train",
        training_stages["train"],
        own_keys=training_keys["train"],
        snapshot_stem="train_stage",
    )
    resolved, keys, _ = resolve_stage_configs(
        SpeechLMSystem, ["pack_model"], configs, {}
    )
    system = SpeechLMSystem(configs=configs, resolved_configs=(resolved, keys))
    run_stages(system, ["pack_model"])
    pack_dir = Path(resolved["pack_model"].pack_model.out_dir).resolve()
    assert (
        Path(resolved["pack_model"].pack_model.meta_dir) / "pack_model.yaml"
    ).is_file()

    assert (pack_dir / "meta.yaml").is_file()
    assert (pack_dir / "README.md").is_file()
    # The example leaves the trust decision to the reader.
    readme = (pack_dir / "README.md").read_text(encoding="utf-8")
    assert (
        'InferenceModel.from_pretrained("espnet/bagpiper_speechlm_training_lora")'
        in readme
    )
    assert "trust_user_code" not in readme
    assert (pack_dir / "exp" / "bagpiper_lora" / "model.pt").is_file()
    assert (pack_dir / "exp" / "bagpiper_lora" / "train.yaml").is_file()
    assert not (pack_dir / "exp" / "bagpiper_lora" / "train_stage.yaml").exists()
    for excluded in ("checkpoints", "loader_state", "wandb", "understanding"):
        assert not (pack_dir / "exp" / "bagpiper_lora" / excluded).exists()
    assert not (pack_dir / "exp" / "bagpiper_lora" / "train.log").exists()

    packed_inf_yaml = (pack_dir / "conf" / "inference.yaml").read_text(encoding="utf-8")
    assert "${recipe_dir}/exp/bagpiper_lora" in packed_inf_yaml
    assert str(recipe_dir) not in packed_inf_yaml

    # Load from a completely separate directory with BAGPIPER_MODEL unset to
    # prove the bundle is self-contained and portable. BagpiperInference
    # rebuilds the model from bundled configs, so untrusted loading is refused
    # and trust_user_code=True is required.
    caller_dir = tmp_path / "external_caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    monkeypatch.delenv("BAGPIPER_MODEL", raising=False)

    with pytest.raises(ValueError, match="may not build"):
        InferenceModel.from_packed(pack_dir, trust_user_code=False)

    preprocessor = Mock()
    preprocessor.collate_fn.return_value = {"keys": [], "seqs": torch.tensor([0])}
    fake_model = Mock()
    fake_model.inference.return_value = (model_reply, None)
    fake_native = LocalBagpiper(
        fake_model,
        preprocessor,
        PAPER_DECODING,
        PAPER_DECODING,
        "cpu",
        torch.float32,
        tts_system="Generation instructions",
    )
    with patch.object(
        LocalBagpiper, "from_pretrained", return_value=fake_native
    ) as loader:
        packed_model = InferenceModel.from_packed(pack_dir, trust_user_code=True)
        loaded_dir = Path(loader.call_args.args[0]).resolve()
        assert loaded_dir == (pack_dir / "exp" / "bagpiper_lora").resolve()
        result = packed_model(sample)
        assert result["text"] == expected_text
        if "audio" in result:
            assert result["audio"].rate == 16000
