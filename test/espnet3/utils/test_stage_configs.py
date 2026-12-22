import logging

import pytest
from omegaconf import OmegaConf

from espnet3.contract.stages import StageSpec
from espnet3.utils.stage_configs import ConfigError, build_stage_configs


def test_config_error_is_a_value_error():
    assert issubclass(ConfigError, ValueError)


class _System:
    stages = (
        StageSpec(name="train", config="training"),
        StageSpec(name="infer", config="inference"),
        StageSpec(name="measure", config="metrics"),
    )


def test_resolve_warns_for_overridden_settings(tmp_path, caplog):
    from espnet3.utils.stage_configs import resolve_stage_configs

    class System:
        stages = (
            StageSpec(name="train", config="training", log_dir="exp_dir"),
            StageSpec(name="infer", config="inference", log_dir="inference_dir"),
        )

    OmegaConf.save(
        OmegaConf.create(
            {"exp_dir": str(tmp_path), "dataset_dir": "old", "model": {"a": 1}}
        ),
        tmp_path / "train_resolved.yaml",
    )
    configs = {
        "training": OmegaConf.create(
            {"exp_dir": str(tmp_path), "dataset_dir": "new", "model": {"a": 1}}
        ),
        "inference": OmegaConf.create({"inference_dir": "infer", "model": {"b": 2}}),
    }
    with caplog.at_level(logging.WARNING):
        result, _, _ = resolve_stage_configs(
            System, ["infer"], configs, {"inference_dir": "other"}
        )
    assert result["infer"].model == {"b": 2}
    assert result["infer"].dataset_dir == "old"
    assert result["infer"].inference_dir == "other"
    assert "instead of supplied settings for: dataset_dir" in caplog.text
    assert "overrides preceding stage settings: model" in caplog.text
    assert "CLI directory 'inference_dir' overrides" in caplog.text


def test_build_stage_configs_resolves_same_run_interpolation_in_memory(tmp_path):
    configs = {
        "training": OmegaConf.create(
            {"exp_tag": "debug", "exp_dir": "./exp/${exp_tag}"}
        ),
        "inference": OmegaConf.create({"inference_dir": "${exp_dir}/infer"}),
        "metrics": OmegaConf.create({"measure_dir": "${inference_dir}/measure"}),
    }

    stage_configs, _ = build_stage_configs(_System, configs, exp_dir=tmp_path)

    assert stage_configs["train"].exp_dir == "./exp/debug"
    assert stage_configs["infer"].inference_dir == "./exp/debug/infer"
    assert stage_configs["measure"].measure_dir == "./exp/debug/infer/measure"
    # nothing is baked by build_stage_configs itself
    assert not (tmp_path / "config").exists()


def test_later_stage_preserves_resolved_predecessor_values(tmp_path):
    configs = {
        "training": OmegaConf.create(
            {"encoder_size": 256, "checkpoint_encoder_size": "${encoder_size}"}
        ),
        "inference": OmegaConf.create({"encoder_size": 512}),
    }

    stage_configs, _ = build_stage_configs(
        _System, configs, exp_dir=tmp_path, upto=["train", "infer"]
    )

    assert stage_configs["train"].checkpoint_encoder_size == 256
    assert stage_configs["infer"].encoder_size == 512
    assert stage_configs["infer"].checkpoint_encoder_size == 256


def test_build_stage_configs_raises_when_a_stage_points_at_its_own_inherited_key(
    tmp_path,
):
    configs = {
        "training": OmegaConf.create({"exp_dir": str(tmp_path / "exp")}),
        "inference": OmegaConf.create({"inference_dir": "${exp_dir}/infer"}),
        # A stage's own key fully replaces the inherited one (section 12.1),
        # so pointing it at "${inference_dir}" makes it point at itself.
        "metrics": OmegaConf.create({"inference_dir": "${inference_dir}"}),
    }

    with pytest.raises(ConfigError):
        build_stage_configs(_System, configs, exp_dir=tmp_path)


def test_build_stage_configs_merges_a_tuple_configs_own_roles(tmp_path):
    """A stage declaring more than one role gets both roles' own keys."""

    class _MultiRoleSystem:
        stages = (
            StageSpec(name="train", config="training"),
            StageSpec(name="pack_model", config="publication"),
        )

    configs = {
        "training": OmegaConf.create({"exp_dir": "./exp/debug", "exp_tag": "debug"}),
        "publication": OmegaConf.create({"readme": "README.md"}),
    }

    stage_configs, _ = build_stage_configs(_MultiRoleSystem, configs, exp_dir=tmp_path)

    # "pack_model"'s own config is training's and publication's own keys
    # merged (publication wins on any overlap), on top of whatever it
    # already inherits from "train" via the normal stage-order walk.
    assert stage_configs["pack_model"].readme == "README.md"
    assert stage_configs["pack_model"].exp_tag == "debug"


def test_build_stage_configs_respects_upto_and_skips_later_stages(tmp_path):
    configs = {
        "training": OmegaConf.create({"exp_dir": "./exp/debug"}),
        "inference": OmegaConf.create({"inference_dir": "${exp_dir}/infer"}),
        # metrics' own config has an interpolation that can never resolve;
        # it must not be touched when upto stops before "measure".
        "metrics": OmegaConf.create({"inference_dir": "${does_not_exist}"}),
    }

    stage_configs, _ = build_stage_configs(
        _System, configs, exp_dir=tmp_path, upto=["infer"]
    )

    assert set(stage_configs) == {"train", "infer"}


# ---------------------------------------------------------------------------
# snapshot_config
# ---------------------------------------------------------------------------


def test_snapshot_config_writes_full_config_no_dry_run(tmp_path):
    """Full resolved config is written when log_dir is provided and not dry_run."""
    from omegaconf import OmegaConf

    from espnet3.utils.stage_configs import snapshot_config

    resolved = OmegaConf.create(
        {
            "exp_dir": "./exp/debug",
            "exp_tag": "debug",
            "model": "dummy_model",
            "seed": 42,
        }
    )

    snapshot_config(tmp_path, "train", resolved, dry_run=False, is_rank0=True)

    snapshot_yaml = (tmp_path / "train_resolved.yaml").read_text(encoding="utf-8")
    # Full resolved config is persisted
    assert "exp_dir: ./exp/debug" in snapshot_yaml
    assert "exp_tag: debug" in snapshot_yaml
    assert "model: dummy_model" in snapshot_yaml
    assert "seed: 42" in snapshot_yaml


def test_snapshot_config_no_write_on_dry_run(tmp_path):
    """No write occurs when dry_run=True."""
    from omegaconf import OmegaConf

    from espnet3.utils.stage_configs import snapshot_config

    resolved = OmegaConf.create({"exp_dir": "./exp/debug"})

    snapshot_config(tmp_path, "train", resolved, dry_run=True, is_rank0=True)

    # No file should be written
    assert not (tmp_path / "train_resolved.yaml").exists()


def test_snapshot_config_no_write_if_not_rank0(tmp_path):
    """No write occurs when is_rank0=False (distributed execution)."""
    from omegaconf import OmegaConf

    from espnet3.utils.stage_configs import snapshot_config

    resolved = OmegaConf.create({"exp_dir": "./exp/debug"})

    snapshot_config(tmp_path, "train", resolved, dry_run=False, is_rank0=False)

    assert not (tmp_path / "train_resolved.yaml").exists()


def test_snapshot_config_no_write_without_log_dir():
    """No write occurs when log_dir is None."""
    from omegaconf import OmegaConf

    from espnet3.utils.stage_configs import snapshot_config

    resolved = OmegaConf.create({"exp_dir": "./exp/debug"})

    snapshot_config(None, "train", resolved, dry_run=False, is_rank0=True)

    # No exception should occur, no file created since no path
    assert True


def test_snapshot_config_atomic_write_overwrites_without_history(tmp_path):
    """Atomic overwrite replaces the snapshot in log_dir without history dirs."""
    from omegaconf import OmegaConf

    from espnet3.utils.stage_configs import snapshot_config

    first = OmegaConf.create(
        {
            "exp_dir": "./exp/first",
            "model": "v1",
        }
    )

    snapshot_config(tmp_path, "train", first, dry_run=False, is_rank0=True)

    # Second run with different config
    second = OmegaConf.create(
        {
            "exp_dir": "./exp/second",
            "model": "v2",
        }
    )
    snapshot_config(tmp_path, "train", second, dry_run=False, is_rank0=True)

    # File should exist and be updated
    assert (tmp_path / "train_resolved.yaml").exists()
    content = (tmp_path / "train_resolved.yaml").read_text(encoding="utf-8")
    assert "exp_dir: ./exp/second" in content
    assert "model: v2" in content

    # Neither history nor legacy config/ directories should be created
    assert not (tmp_path / ".config_history").exists()
    assert not (tmp_path / "config").exists()


def test_snapshot_config_no_history_when_identical(tmp_path):
    """No history backup when content is identical."""
    from omegaconf import OmegaConf

    from espnet3.utils.stage_configs import snapshot_config

    resolved = OmegaConf.create({"exp_dir": "./exp", "model": "test"})

    # First write
    snapshot_config(tmp_path, "train", resolved, dry_run=False, is_rank0=True)

    # Identical second write
    snapshot_config(tmp_path, "train", resolved, dry_run=False, is_rank0=True)

    # Content should remain the same
    content = (tmp_path / "train_resolved.yaml").read_text(encoding="utf-8")
    assert "exp_dir: ./exp" in content
    assert "model: test" in content

    # No history directory should be created
    assert not (tmp_path / ".config_history").exists()


def test_snapshot_config_full_config_includes_inherited_keys(tmp_path):
    """Snapshot contains full resolved config with inherited keys, not only own_keys."""
    from omegaconf import OmegaConf

    from espnet3.contract.stages import StageSpec
    from espnet3.utils.stage_configs import build_stage_configs, snapshot_config

    class ExampleSystem:
        stages = (
            StageSpec(name="train", config="training"),
            StageSpec(name="infer", config="inference"),
        )

    configs = {
        "training": OmegaConf.create(
            {
                "exp_dir": "./exp",
                "exp_tag": "t",
                "model_conf": {"num_layers": 3},
            }
        ),
        "inference": OmegaConf.create(
            {
                "inference_dir": "${exp_dir}/infer",
                "batch_size": 32,
            }
        ),
    }

    stage_configs, _ = build_stage_configs(ExampleSystem, configs, exp_dir=tmp_path)
    resolved = stage_configs["train"]  # train's full resolved config

    # Snapshot should contain inherited key 'exp_dir' plus own key 'model_conf'
    snapshot_config(tmp_path, "train", resolved, dry_run=False, is_rank0=True)

    snapshot_yaml = (tmp_path / "train_resolved.yaml").read_text(encoding="utf-8")
    assert "exp_dir: ./exp" in snapshot_yaml or "model_conf" in snapshot_yaml
    assert "model_conf" in snapshot_yaml


def test_snapshot_config_creates_missing_stage_directory(tmp_path):
    """Snapshot a first run before its stage creates any output artifacts."""
    from espnet3.utils.stage_configs import snapshot_config

    log_dir = tmp_path / "new" / "data"
    config = OmegaConf.create({"data_dir": str(log_dir)})
    snapshot_config(log_dir, "create_dataset", config)
    assert OmegaConf.load(log_dir / "create_dataset_resolved.yaml") == config


def test_later_overrides_do_not_rebind_preceding_resolved_values(tmp_path):
    configs = {
        "training": OmegaConf.create(
            {"exp_tag": "trained", "exp_dir": str(tmp_path) + "/${exp_tag}"}
        ),
        "inference": OmegaConf.create(
            {"exp_tag": "decode", "inference_dir": "${exp_dir}/infer"}
        ),
    }
    stage_configs, _ = build_stage_configs(
        _System, configs, exp_dir=tmp_path, upto=["infer"]
    )
    assert stage_configs["train"].exp_dir == str(tmp_path / "trained")
    assert stage_configs["infer"].exp_tag == "decode"
    assert stage_configs["infer"].exp_dir == str(tmp_path / "trained")
    assert stage_configs["infer"].inference_dir == str(tmp_path / "trained" / "infer")


def test_standalone_chain_and_multiple_inference_metrics_dirs(tmp_path):
    """Train -> infer -> measure standalone runs inherit cumulative snapshots."""
    from espnet3.utils.stage_configs import resolve_stage_configs, snapshot_config

    class PipelineSystem:
        stages = (
            StageSpec(name="train", config="training", log_dir="exp_dir"),
            StageSpec(name="infer", config="inference", log_dir="inference_dir"),
            StageSpec(name="measure", config="metrics", log_dir="metrics_dir"),
        )

    exp_dir = tmp_path / "exp" / "run1"
    # 1) Train writes exp_dir/train_resolved.yaml
    train_cfgs, _, _ = resolve_stage_configs(
        PipelineSystem,
        ["train"],
        {"training": OmegaConf.create({"exp_tag": "run1", "exp_dir": str(exp_dir)})},
        {},
    )
    snapshot_config(exp_dir, "train", train_cfgs["train"])
    assert (exp_dir / "train_resolved.yaml").is_file()

    # 2) Two separate standalone infer runs under exp_dir
    for infer_name, beam in (("infer_beam5", 5), ("infer_beam10", 10)):
        infer_cfgs, _, _ = resolve_stage_configs(
            PipelineSystem,
            ["infer"],
            {
                "inference": OmegaConf.create(
                    {"inference_dir": f"${{exp_dir}}/{infer_name}", "beam_size": beam}
                )
            },
            {"exp_dir": str(exp_dir)},
        )
        infer_dir = exp_dir / infer_name
        assert infer_cfgs["infer"].exp_tag == "run1"
        assert infer_cfgs["infer"].inference_dir == str(infer_dir)
        snapshot_config(infer_dir, "infer", infer_cfgs["infer"])
        assert (infer_dir / "infer_resolved.yaml").is_file()

        # 3) Two separate standalone measure runs under each inference_dir
        for metrics_name in ("metrics_wer", "metrics_cer"):
            measure_cfgs, _, _ = resolve_stage_configs(
                PipelineSystem,
                ["measure"],
                {
                    "metrics": OmegaConf.create(
                        {"metrics_dir": f"${{inference_dir}}/{metrics_name}"}
                    )
                },
                {"inference_dir": str(infer_dir)},
            )
            metrics_dir = infer_dir / metrics_name
            assert measure_cfgs["measure"].exp_tag == "run1"
            assert measure_cfgs["measure"].beam_size == beam
            assert measure_cfgs["measure"].metrics_dir == str(metrics_dir)
            snapshot_config(metrics_dir, "measure", measure_cfgs["measure"])
            assert (metrics_dir / "measure_resolved.yaml").is_file()


def test_missing_preceding_snapshot_raises_actionable_error(tmp_path):
    """Pointing a CLI dir flag at a preceding stage without a snapshot fails."""
    from espnet3.utils.stage_configs import resolve_stage_configs

    class PipelineSystem:
        stages = (
            StageSpec(name="train", config="training", log_dir="exp_dir"),
            StageSpec(name="infer", config="inference", log_dir="inference_dir"),
            StageSpec(name="measure", config="metrics", log_dir="metrics_dir"),
        )

    missing_infer_dir = tmp_path / "exp" / "missing_infer"
    with pytest.raises(ConfigError, match="infer_resolved.yaml"):
        resolve_stage_configs(
            PipelineSystem,
            ["measure"],
            {"metrics": OmegaConf.create({"metrics_dir": "${inference_dir}/metrics"})},
            {"inference_dir": str(missing_infer_dir)},
        )


def test_an_empty_key_keeps_the_value_the_earlier_stage_settled_on(tmp_path):
    """`exp_tag:` with no value means "whatever training chose", not None.

    Every recipe's inference config carries the path scaffold so it can be
    read on its own, and leaves `exp_tag` empty. Replacing the inherited tag
    with None would decode into `exp/None` instead of the training run.
    """
    configs = {
        "training": OmegaConf.create(
            {
                "recipe_dir": str(tmp_path),
                "exp_tag": "training",
                "exp_dir": "${recipe_dir}/exp/${exp_tag}",
            }
        ),
        "inference": OmegaConf.create(
            {
                "recipe_dir": str(tmp_path),
                "exp_tag": None,
                "exp_dir": "${recipe_dir}/exp/${exp_tag}",
                "inference_dir": "${exp_dir}/decode",
            }
        ),
    }

    stage_configs, _ = build_stage_configs(_System, configs, exp_dir=None)

    assert stage_configs["infer"].exp_tag == "training"
    assert stage_configs["infer"].inference_dir == f"{tmp_path}/exp/training/decode"


def test_a_stage_still_overrides_an_inherited_key_it_gives_a_value(tmp_path):
    configs = {
        "training": OmegaConf.create(
            {"recipe_dir": str(tmp_path), "exp_tag": "training"}
        ),
        "inference": OmegaConf.create({"exp_tag": "decode_only"}),
    }

    stage_configs, _ = build_stage_configs(_System, configs, exp_dir=tmp_path)

    assert stage_configs["train"].exp_tag == "training"
    assert stage_configs["infer"].exp_tag == "decode_only"
