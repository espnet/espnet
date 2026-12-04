# tests/test_task_utils.py
import logging
from argparse import Namespace
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from espnet3.utils.config_utils import load_config_with_defaults

# Replace with your actual module path
# Example: from espnet3task import get_task_class, save_espnet_config, get_espnet_model
from espnet3.utils.task_utils import (
    get_espnet_model,
    get_task_class,
    save_espnet_config,
)

# ===============================================================
# Test Case Summary for Task Wrapper (espnet3.utils.task_utils)
# ===============================================================
#
# Tests for `get_task_class(task_name)`
# | Test Name                               | Description                      |
# |----------------------------------------|-----------------------------------|
# | test_get_task_class_returns_correct_class  | Maps "asr" to ASRTask         |
#


@pytest.mark.parametrize(
    "task_path, expected_cls_name",
    [
        ("espnet2.tasks.asr.ASRTask", "ASRTask"),
        ("espnet2.tasks.asr_transducer.ASRTransducerTask", "ASRTransducerTask"),
        ("espnet2.tasks.asvspoof.ASVSpoofTask", "ASVSpoofTask"),
        ("espnet2.tasks.diar.DiarizationTask", "DiarizationTask"),
        ("espnet2.tasks.enh.EnhancementTask", "EnhancementTask"),
        ("espnet2.tasks.enh_s2t.EnhS2TTask", "EnhS2TTask"),
        (
            "espnet2.tasks.enh_tse.TargetSpeakerExtractionTask",
            "TargetSpeakerExtractionTask",
        ),
        ("espnet2.tasks.gan_svs.GANSVSTask", "GANSVSTask"),
        ("espnet2.tasks.hubert.HubertTask", "HubertTask"),
        ("espnet2.tasks.lm.LMTask", "LMTask"),
        ("espnet2.tasks.mt.MTTask", "MTTask"),
        ("espnet2.tasks.s2st.S2STTask", "S2STTask"),
        ("espnet2.tasks.s2t.S2TTask", "S2TTask"),
        ("espnet2.tasks.slu.SLUTask", "SLUTask"),
        ("espnet2.tasks.spk.SpeakerTask", "SpeakerTask"),
        ("espnet2.tasks.st.STTask", "STTask"),
        ("espnet2.tasks.svs.SVSTask", "SVSTask"),
        ("espnet2.tasks.uasr.UASRTask", "UASRTask"),
    ],
)
@pytest.mark.execution_timeout(30)
def test_get_task_class_returns_correct_class(task_path, expected_cls_name):
    try:
        cls = get_task_class(task_path)
    except RuntimeError as e:
        # Skip when optional dependencies pull in broken binary wheels (e.g., sklearn)
        if "numpy.dtype size changed" in str(e):
            pytest.skip(
                "Skipped due to incompatible optional dependencies in test env."
            )
        raise
    assert cls.__name__ == expected_cls_name


def test_get_espnet_model():
    from espnet2.tasks.asr import ASRTask

    default_config = ASRTask.get_default_config()
    default_config["token_list"] = ["<blank>", "a", "b", "c"]
    default_config["model_conf"]["ctc_weight"] = 1.0
    model = ASRTask.build_model(Namespace(**default_config))
    model_espnet3 = get_espnet_model("espnet2.tasks.asr.ASRTask", default_config)
    assert str(model) == str(model_espnet3)  # Check all attributes are the same


def test_get_espnet_model_rejects_none_config():
    # Without this guard, a None/empty config reaches ez_task.build_model and
    # fails deep inside ESPnet2 task construction with a low-level
    # AttributeError/TypeError that does not say what is actually missing.
    with pytest.raises(ValueError, match="model"):
        get_espnet_model("espnet2.tasks.asr.ASRTask", None)


def test_get_espnet_model_rejects_empty_dict_config():
    """Same guard, for the empty-mapping shape an unset `model:` produces."""
    with pytest.raises(ValueError, match="model"):
        get_espnet_model("espnet2.tasks.asr.ASRTask", {})


def test_save_espnet_config(tmp_path):
    config_path = Path("test_utils") / "espnet3" / "config" / "model_ctc.yaml"
    output_file = tmp_path / "config.yaml"
    save_espnet_config(
        "espnet2.tasks.asr.ASRTask", load_config_with_defaults(config_path), output_file
    )
    assert output_file.exists()


def test_save_espnet_config_accepts_output_directory(tmp_path):
    config_path = Path("test_utils") / "espnet3" / "config" / "model_ctc.yaml"
    output_dir = tmp_path / "saved_config"
    save_espnet_config(
        "espnet2.tasks.asr.ASRTask", load_config_with_defaults(config_path), output_dir
    )
    assert (output_dir / "config.yaml").exists()


def test_save_espnet_config_avoids_yaml_aliases(tmp_path):
    shared_obj = {"a": 1, "b": [1, 2, 3]}
    config = {
        "model": {
            "_target_": "espnet2.asr.ctc.CTC",
            "shared_1": shared_obj,
            "shared_2": shared_obj,
        },
        "dataset": None,
        "token_list": ["<blank>", "a", "b", "c"],
    }
    output_file = tmp_path / "config.yaml"

    save_espnet_config("espnet2.tasks.asr.ASRTask", config, output_file)

    content = output_file.read_text(encoding="utf-8")
    assert "&id" not in content
    assert "*id" not in content


def test_save_espnet_config_keeps_split_preprocessor_configs(tmp_path):
    config = {
        "model": {
            "_target_": "espnet2.asr.ctc.CTC",
        },
        "dataset": {
            "preprocessor": {
                "_target_": "espnet2.train.preprocessor.CommonPreprocessor",
                "token_type": "char",
                "train": {
                    "text_name": "train_text",
                },
                "valid": {
                    "text_name": "valid_text",
                },
            }
        },
        "token_list": ["<blank>", "a", "b", "c"],
    }
    output_file = tmp_path / "config.yaml"

    save_espnet_config("espnet2.tasks.asr.ASRTask", config, output_file)

    content = output_file.read_text(encoding="utf-8")
    assert "dataset:" in content
    assert "  preprocessor:" in content
    assert "    train:" in content
    assert "text_name: train_text" in content
    assert "    valid:" in content
    assert "text_name: valid_text" in content


def test_save_espnet_config_handles_split_preprocessor_list_values(tmp_path):
    config = {
        "model": {
            "_target_": "espnet2.asr.ctc.CTC",
        },
        "dataset": {
            "preprocessor": OmegaConf.create(
                {
                    "token_type": "char",
                    "train": {
                        "_target_": (
                            "egs3.mini_an4.esp2_asr.src.preprocessor."
                            "MiniAn4TokenizeSpeedPerturbPreprocessor"
                        ),
                        "speed_perturb_factors": [0.95, 1.05],
                    },
                    "valid": {
                        "_target_": (
                            "egs3.mini_an4.esp2_asr.src.preprocessor."
                            "MiniAn4TokenizeSpeedPerturbPreprocessor"
                        ),
                        "speed_perturb_prob": 0.0,
                    },
                }
            )
        },
        "token_list": ["<blank>", "a", "b", "c"],
    }
    output_file = tmp_path / "config.yaml"

    save_espnet_config("espnet2.tasks.asr.ASRTask", config, output_file)

    content = output_file.read_text(encoding="utf-8")
    assert "  preprocessor:" in content
    assert "speed_perturb_factors:" in content
    assert "- 0.95" in content
    assert "- 1.05" in content


def test_save_espnet_config_flattens_shared_abs_preprocessor(tmp_path):
    config = {
        "model": {
            "_target_": "espnet2.asr.ctc.CTC",
        },
        "dataset": {
            "preprocessor": {
                "_target_": "espnet2.train.preprocessor.CommonPreprocessor",
                "token_type": "char",
                "text_name": "train_text",
            }
        },
        "token_list": ["<blank>", "a", "b", "c"],
    }
    output_file = tmp_path / "config.yaml"

    save_espnet_config("espnet2.tasks.asr.ASRTask", config, output_file)

    content = output_file.read_text(encoding="utf-8")
    assert "dataset: {}" in content
    assert "  preprocessor:" not in content
    assert "text_name: train_text" in content


def test_save_espnet_config_inlines_token_list_file(tmp_path):
    """Ensure a token_list path is replaced by its contents before dumping."""
    token_list = tmp_path / "token_list"
    token_list.write_text("neutral\nhappy\n<unk>\n", encoding="utf-8")
    config = {
        "model": {"_target_": "espnet2.asr.ctc.CTC"},
        "token_list": str(token_list),
    }
    output_file = tmp_path / "config.yaml"

    save_espnet_config("espnet2.tasks.asr.ASRTask", config, output_file)

    saved = yaml.safe_load(output_file.read_text(encoding="utf-8"))
    assert saved["token_list"] == ["neutral", "happy", "<unk>"]


def test_save_espnet_config_keeps_an_inline_token_list(tmp_path):
    """Ensure a token_list that is already a list is dumped unchanged."""
    config = {
        "model": {"_target_": "espnet2.asr.ctc.CTC"},
        "token_list": ["<blank>", "a", "b", "c"],
    }
    output_file = tmp_path / "config.yaml"

    save_espnet_config("espnet2.tasks.asr.ASRTask", config, output_file)

    saved = yaml.safe_load(output_file.read_text(encoding="utf-8"))
    assert saved["token_list"] == ["<blank>", "a", "b", "c"]


def test_save_espnet_config_warns_on_missing_token_list_file(tmp_path, caplog):
    """Ensure a path that does not exist warns and is left as it is."""
    missing = tmp_path / "missing_token_list"
    config = {
        "model": {"_target_": "espnet2.asr.ctc.CTC"},
        "token_list": str(missing),
    }
    output_file = tmp_path / "config.yaml"

    with caplog.at_level(logging.WARNING):
        save_espnet_config("espnet2.tasks.asr.ASRTask", config, output_file)

    assert "token_list path does not exist" in caplog.text
    saved = yaml.safe_load(output_file.read_text(encoding="utf-8"))
    assert saved["token_list"] == str(missing)
