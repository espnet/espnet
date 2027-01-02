import logging
import os
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from espnet3.contract.stages import StageSpec
from espnet3.systems.esp2_asr.system import ASRSystem
from espnet3.utils.config_utils import load_and_merge_config
from espnet3.utils.run_utils import ConfigError
from espnet3.utils.stage_configs import resolve_stage_configs, snapshot_config


class _TreeSystem:
    stages = (
        StageSpec(name="train", config="training", log_dir="exp_dir"),
        StageSpec(name="infer", config="inference", log_dir="inference_dir"),
        StageSpec(name="measure", config="metrics", log_dir="metrics_dir"),
    )


def _training(exp_dir: Path, value: str = "original"):
    return OmegaConf.create(
        {
            "exp_dir": str(exp_dir),
            "recipe_dir": ".",
            "training_value": value,
        }
    )


def _inference(name: str):
    return OmegaConf.create(
        {
            "inference_dir": f"${{exp_dir}}/{name}",
            "inference_value": name,
        }
    )


def _metrics(name: str):
    return OmegaConf.create(
        {
            "metrics_dir": f"${{inference_dir}}/{name}",
            "metrics_value": name,
        }
    )


def test_sibling_inference_runs_keep_independent_snapshots(tmp_path):
    train_dir = tmp_path / "train"
    train_cfgs, _, _ = resolve_stage_configs(
        _TreeSystem,
        ["train"],
        {"training": _training(train_dir), "inference": None, "metrics": None},
        {},
    )
    snapshot_config(train_dir, "train", train_cfgs["train"])

    siblings = []
    for name in ("infer_a", "infer_b"):
        configs, _, _ = resolve_stage_configs(
            _TreeSystem,
            ["infer"],
            {"training": None, "inference": _inference(name), "metrics": None},
            {"exp_dir": str(train_dir)},
        )
        inference_dir = Path(configs["infer"].inference_dir)
        snapshot_config(inference_dir, "infer", configs["infer"])
        siblings.append(inference_dir)

    assert siblings == [train_dir / "infer_a", train_dir / "infer_b"]
    assert (siblings[0] / "infer.yaml").is_file()
    assert (siblings[1] / "infer.yaml").is_file()
    assert not (train_dir / "config").exists()


def test_inference_keeps_resolved_training_values_on_replay_and_same_run(tmp_path):
    train_dir = tmp_path / "train"
    training = _training(train_dir)
    training.encoder_size = 256
    training.checkpoint_encoder_size = "${encoder_size}"
    inference = _inference("beam20")
    inference.encoder_size = 512
    together, keys, _ = resolve_stage_configs(
        _TreeSystem,
        ["train", "infer"],
        {"training": training, "inference": inference},
        {},
    )
    snapshot_config(train_dir, "train", together["train"], own_keys=keys["train"])
    replayed, _, _ = resolve_stage_configs(
        _TreeSystem,
        ["infer"],
        {"inference": inference},
        {"exp_dir": str(train_dir)},
    )

    assert together["train"].checkpoint_encoder_size == 256
    for configs in (together, replayed):
        assert configs["infer"].encoder_size == 512
        assert configs["infer"].checkpoint_encoder_size == 256


def test_metrics_run_is_child_of_selected_inference(tmp_path):
    train_dir = tmp_path / "train"
    train_cfgs, _, _ = resolve_stage_configs(
        _TreeSystem,
        ["train"],
        {"training": _training(train_dir), "inference": None, "metrics": None},
        {},
    )
    snapshot_config(train_dir, "train", train_cfgs["train"])

    infer_cfgs, _, _ = resolve_stage_configs(
        _TreeSystem,
        ["infer"],
        {"training": None, "inference": _inference("beam10"), "metrics": None},
        {"exp_dir": str(train_dir)},
    )
    inference_dir = Path(infer_cfgs["infer"].inference_dir)
    snapshot_config(inference_dir, "infer", infer_cfgs["infer"])

    metric_cfgs, _, _ = resolve_stage_configs(
        _TreeSystem,
        ["measure"],
        {"training": None, "inference": None, "metrics": _metrics("wer")},
        {"inference_dir": str(inference_dir)},
    )
    metrics_dir = Path(metric_cfgs["measure"].metrics_dir)
    snapshot_config(metrics_dir, "measure", metric_cfgs["measure"])

    assert metrics_dir == inference_dir / "wer"
    assert (metrics_dir / "measure.yaml").is_file()


def test_replay_from_metrics_leaf_recovers_inference_and_training(tmp_path):
    train_dir = tmp_path / "train"
    train_cfgs, _, _ = resolve_stage_configs(
        _TreeSystem,
        ["train"],
        {"training": _training(train_dir), "inference": None, "metrics": None},
        {},
    )
    snapshot_config(train_dir, "train", train_cfgs["train"])

    infer_cfgs, infer_keys, _ = resolve_stage_configs(
        _TreeSystem,
        ["infer"],
        {"training": None, "inference": _inference("beam20"), "metrics": None},
        {"exp_dir": str(train_dir)},
    )
    inference_dir = Path(infer_cfgs["infer"].inference_dir)
    snapshot_config(
        inference_dir, "infer", infer_cfgs["infer"], own_keys=infer_keys["infer"]
    )

    metric_cfgs, metric_keys, _ = resolve_stage_configs(
        _TreeSystem,
        ["measure"],
        {"training": None, "inference": None, "metrics": _metrics("wer")},
        {"inference_dir": str(inference_dir)},
    )
    metrics_dir = Path(metric_cfgs["measure"].metrics_dir)
    snapshot_config(
        metrics_dir, "measure", metric_cfgs["measure"], own_keys=metric_keys["measure"]
    )

    replay, own_keys, available = resolve_stage_configs(
        _TreeSystem,
        ["measure"],
        {"training": None, "inference": None, "metrics": None},
        {"metrics_dir": str(metrics_dir)},
    )

    assert replay["train"].exp_dir == str(train_dir)
    assert replay["infer"].inference_dir == str(inference_dir)
    assert replay["measure"].metrics_dir == str(metrics_dir)
    assert {"train", "infer", "measure"} <= available
    assert own_keys["train"] is None
    assert (
        own_keys["infer"] == infer_keys["infer"] == ("inference_dir", "inference_value")
    )
    assert (
        own_keys["measure"]
        == metric_keys["measure"]
        == ("metrics_dir", "metrics_value")
    )


def test_snapshot_with_invalid_stage_keys_is_rejected(tmp_path):
    (tmp_path / "infer.yaml").write_text(
        '# espnet3 stage keys: ["unknown"]\nmodel: {}\n', encoding="utf-8"
    )

    with pytest.raises(ConfigError, match=r"infer.yaml: invalid stage keys"):
        resolve_stage_configs(
            _TreeSystem, ["infer"], {}, {"inference_dir": str(tmp_path)}
        )


def test_leaf_replay_ignores_stale_downstream_hint_from_data_snapshot(tmp_path):
    data_dir = tmp_path / "data_v1"
    stale_train_dir = data_dir / "exp" / "stale"
    actual_train_dir = data_dir / "exp" / "actual"

    data_snapshot = OmegaConf.create(
        {
            "data_dir": str(data_dir),
            "exp_dir": str(stale_train_dir),
            "training_value": "data",
        }
    )
    snapshot_config(data_dir, "create_dataset", data_snapshot)

    stale_train = _training(stale_train_dir, value="stale")
    snapshot_config(stale_train_dir, "train", stale_train)

    actual_train = _training(actual_train_dir, value="actual")
    actual_train.data_dir = str(data_dir)
    snapshot_config(actual_train_dir, "train", actual_train)

    inference_dir = actual_train_dir / "beam10"
    infer_snapshot = OmegaConf.create(
        {
            "data_dir": str(data_dir),
            "exp_dir": str(actual_train_dir),
            "inference_dir": str(inference_dir),
            "inference_value": "beam10",
        }
    )
    snapshot_config(inference_dir, "infer", infer_snapshot)

    metrics_dir = inference_dir / "wer"
    metrics_snapshot = OmegaConf.create(
        {
            "data_dir": str(data_dir),
            "exp_dir": str(actual_train_dir),
            "inference_dir": str(inference_dir),
            "metrics_dir": str(metrics_dir),
            "metrics_value": "wer",
        }
    )
    snapshot_config(metrics_dir, "measure", metrics_snapshot)

    stale_training = _training(stale_train_dir, value="supplied-stale")
    stale_training.data_dir = str(data_dir)
    replay, _, _ = resolve_stage_configs(
        _DataTreeSystem,
        ["measure"],
        {"training": stale_training, "inference": None, "metrics": None},
        {"metrics_dir": str(metrics_dir)},
    )

    assert replay["train"].exp_dir == str(actual_train_dir)
    assert replay["train"].training_value == "actual"


def test_saved_predecessor_wins_with_difference_warning(tmp_path, caplog):
    train_dir = tmp_path / "train"
    train_cfgs, _, _ = resolve_stage_configs(
        _TreeSystem,
        ["train"],
        {"training": _training(train_dir), "inference": None, "metrics": None},
        {},
    )
    snapshot_config(train_dir, "train", train_cfgs["train"])

    with caplog.at_level(logging.WARNING):
        configs, _, _ = resolve_stage_configs(
            _TreeSystem,
            ["infer"],
            {
                "training": _training(train_dir, value="changed"),
                "inference": _inference("infer"),
                "metrics": None,
            },
            {"exp_dir": str(train_dir)},
        )

    assert configs["infer"].training_value == "original"
    assert "Differing top-level keys" in caplog.text
    assert "training_value" in caplog.text


def test_unchanged_predecessor_config_does_not_warn(tmp_path, caplog):
    training = OmegaConf.create(
        {"root": str(tmp_path), "exp_dir": "${root}/train", "lr": 1, "empty": None}
    )
    configs = {"training": training, "inference": _inference("infer"), "metrics": None}
    trained, _, _ = resolve_stage_configs(_TreeSystem, ["train"], configs, {})
    snapshot_config(tmp_path / "train", "train", trained["train"])

    with caplog.at_level(logging.WARNING):
        resolve_stage_configs(_TreeSystem, ["infer"], configs, {})
    assert "Differing" not in caplog.text

    training.lr = 2
    with caplog.at_level(logging.WARNING):
        resolve_stage_configs(_TreeSystem, ["infer"], configs, {})
    assert caplog.text.rstrip().endswith("keys: lr")


class _DataTreeSystem:
    stages = (
        StageSpec(name="create_dataset", config="training", log_dir="data_dir"),
        StageSpec(name="train", config="training", log_dir="exp_dir"),
        StageSpec(name="infer", config="inference", log_dir="inference_dir"),
        StageSpec(name="measure", config="metrics", log_dir="metrics_dir"),
    )


def _data_training(data_dir: Path, train_name: str):
    return OmegaConf.create(
        {
            "recipe_dir": ".",
            "data_dir": str(data_dir),
            "exp_dir": f"${{data_dir}}/exp/{train_name}",
            "training_value": train_name,
        }
    )


def test_data_node_can_have_multiple_training_children(tmp_path):
    data_dir = tmp_path / "data_v1"

    # Materialize one data variation. Its full snapshot happens to contain the
    # exp_dir of the config that created it, but that is a downstream hint,
    # not part of the data node's identity.
    data_cfgs, _, _ = resolve_stage_configs(
        _DataTreeSystem,
        ["create_dataset"],
        {
            "training": _data_training(data_dir, "bootstrap"),
            "inference": None,
            "metrics": None,
        },
        {},
    )
    snapshot_config(data_dir, "create_dataset", data_cfgs["create_dataset"])

    children = []
    for train_name in ("train_v1", "train_v2"):
        configs, _, _ = resolve_stage_configs(
            _DataTreeSystem,
            ["train"],
            {
                "training": _data_training(data_dir, train_name),
                "inference": None,
                "metrics": None,
            },
            {"data_dir": str(data_dir)},
        )
        train_dir = Path(configs["train"].exp_dir)
        snapshot_config(train_dir, "train", configs["train"])
        children.append(train_dir)

    assert children == [
        data_dir / "exp" / "train_v1",
        data_dir / "exp" / "train_v2",
    ]
    assert (data_dir / "create_dataset.yaml").is_file()
    assert (children[0] / "train.yaml").is_file()
    assert (children[1] / "train.yaml").is_file()


class _AdjacentTrainingSystem:
    stages = (
        StageSpec(name="create_dataset", config="training", log_dir="data_dir"),
        StageSpec(name="train", config="training", log_dir="exp_dir"),
    )


def test_adjacent_same_role_stage_does_not_leak_full_parent_snapshot(tmp_path):
    data_dir = tmp_path / "data_v1"
    bootstrap = OmegaConf.create(
        {
            "data_dir": str(data_dir),
            "exp_dir": str(data_dir / "exp" / "bootstrap"),
            "bootstrap_only": "must_not_leak",
        }
    )
    data_cfgs, _, _ = resolve_stage_configs(
        _AdjacentTrainingSystem,
        ["create_dataset"],
        {"training": bootstrap},
        {},
    )
    snapshot_config(data_dir, "create_dataset", data_cfgs["create_dataset"])

    train = OmegaConf.create(
        {
            "data_dir": str(data_dir),
            "exp_dir": str(data_dir / "exp" / "training_b"),
            "training_only": "fresh",
        }
    )
    resolved, _, _ = resolve_stage_configs(
        _AdjacentTrainingSystem,
        ["train"],
        {"training": train},
        {"data_dir": str(data_dir)},
    )

    assert resolved["train"].data_dir == str(data_dir)
    assert resolved["train"].training_only == "fresh"
    assert "bootstrap_only" not in resolved["train"]


class _StatsTrainingSystem:
    stages = (
        StageSpec(name="collect_stats", config="training", log_dir="stats_dir"),
        StageSpec(name="train", config="training", log_dir="exp_dir"),
    )


def test_reused_stats_dir_does_not_leak_previous_training_variant(tmp_path):
    stats_dir = tmp_path / "stats"
    training_a = OmegaConf.create(
        {
            "stats_dir": str(stats_dir),
            "exp_dir": str(tmp_path / "exp" / "training_a"),
            "training_a_only": "must_not_leak",
        }
    )
    stats_cfgs, _, _ = resolve_stage_configs(
        _StatsTrainingSystem,
        ["collect_stats"],
        {"training": training_a},
        {},
    )
    snapshot_config(stats_dir, "collect_stats", stats_cfgs["collect_stats"])

    training_b = OmegaConf.create(
        {
            "stats_dir": str(stats_dir),
            "exp_dir": str(tmp_path / "exp" / "training_b"),
            "training_b_only": "fresh",
        }
    )
    resolved, _, _ = resolve_stage_configs(
        _StatsTrainingSystem,
        ["train"],
        {"training": training_b},
        {"stats_dir": str(stats_dir)},
    )

    assert resolved["train"].stats_dir == str(stats_dir)
    assert resolved["train"].exp_dir == str(tmp_path / "exp" / "training_b")
    assert resolved["train"].training_b_only == "fresh"
    assert "training_a_only" not in resolved["train"]


def _shared_stats_training(tmp_path, tag):
    return OmegaConf.create(
        {
            "stats_dir": str(tmp_path / "stats"),
            "exp_tag": tag,
            "exp_dir": f"{tmp_path}/exp/${{exp_tag}}",
            "data_dir": str(tmp_path / "data"),
            "hop_length": 160,
            "dataset": {"train": [{"data_src": "a"}], "test": [{"name": "t1"}]},
            "model": {
                "frontend_conf": {"hop_length": "${hop_length}"},
                "encoder_conf": {"num_blocks": 2},
            },
        }
    )


@pytest.mark.parametrize(
    "key, value, warns",
    [
        ("hop_length", 128, "model.frontend_conf"),
        ("dataset.train", [{"data_src": "b"}], "dataset.train"),
        ("data_dir", "other_data", "data_dir"),
        ("dataset_dir", "other_corpus", "dataset_dir"),
        ("dataset._target_", "other.Dataset", "dataset._target_"),
        ("model.preprocessor_conf", {"fs": 8000}, "model.preprocessor_conf"),
        ("model.src_token_list", "src.txt", "model.src_token_list"),
        ("model.bpemodel", "bpe.model", "model.bpemodel"),
        ("model.src_bpemodel", "src.model", "model.src_bpemodel"),
        ("model.encoder_conf.num_blocks", 6, None),
        ("dataset.test", [{"name": "t2"}], None),
    ],
)
def test_train_warns_when_shared_stats_used_other_data_settings(
    tmp_path, caplog, key, value, warns
):
    first, _, _ = resolve_stage_configs(
        _StatsTrainingSystem,
        ["collect_stats"],
        {"training": _shared_stats_training(tmp_path, "a")},
        {},
    )
    snapshot_config(tmp_path / "stats", "collect_stats", first["collect_stats"])

    training = _shared_stats_training(tmp_path, "b")
    OmegaConf.update(training, key, value, merge=False)
    with caplog.at_level(logging.WARNING):
        resolve_stage_configs(
            _StatsTrainingSystem, ["train"], {"training": training}, {}
        )

    messages = [r.getMessage() for r in caplog.records if "statistics" in r.message]
    if warns is None:
        assert messages == []
    else:
        [message] = messages
        assert f"collect them: {warns}. If" in message
        assert str(tmp_path / "stats" / "collect_stats.yaml") in message


def _warned_settings(caplog):
    """Return the setting names listed in the shared statistics warning."""
    messages = [r.getMessage() for r in caplog.records if "statistics" in r.message]
    if not messages:
        return []
    [message] = messages
    names = message.split("used to collect them: ")[1].split(". If the change")[0]
    return names.split(", ")


def _reuse_stats(tmp_path, collected, trained):
    """Collect statistics with one config and resolve train with another."""
    first, _, _ = resolve_stage_configs(
        _StatsTrainingSystem, ["collect_stats"], {"training": collected}, {}
    )
    snapshot_config(tmp_path / "stats", "collect_stats", first["collect_stats"])
    resolve_stage_configs(_StatsTrainingSystem, ["train"], {"training": trained}, {})


@pytest.mark.parametrize("same", ["data/", "./data", "exp/../data", "absolute"])
def test_the_same_path_written_differently_does_not_warn(
    tmp_path, caplog, monkeypatch, same
):
    monkeypatch.chdir(tmp_path)
    same = str(tmp_path / "data") if same == "absolute" else same
    configs = []
    for path in ("data", same):
        config = _shared_stats_training(tmp_path, "a")
        config.data_dir = path
        config.dataset.train = [{"data_src_args": {"data_path": path}}]
        config.train_unregistered_specifier = [f"dialogue:set:{path}"]
        configs.append(config)
    with caplog.at_level(logging.WARNING):
        _reuse_stats(tmp_path, *configs)
    # A Windows drive letter adds a colon to the specifier, so the absolute
    # form is compared only on the other systems.
    expected = []
    if os.name == "nt" and os.path.isabs(same):
        expected = ["train_unregistered_specifier"]
    assert _warned_settings(caplog) == expected


@pytest.mark.parametrize(
    "key, value, warned",
    [
        ("trainer.max_step", 10, []),
        ("multimodal_io.continuous_audio.attn_implementation", "sdpa", []),
        ("preprocessor.loss_region", "all", []),
        (
            "multimodal_io.text.tokenizer_name",
            "other",
            ["speechlm_config:multimodal_io"],
        ),
        (
            "preprocessor.audio_input",
            "discrete_audio",
            ["speechlm_config:preprocessor.audio_input"],
        ),
    ],
)
def test_native_speechlm_settings_that_change_lengths_warn(
    tmp_path, caplog, key, value, warned
):
    native = OmegaConf.create(
        {
            "job_type": "speechlm",
            "multimodal_io": {
                "text": {"tokenizer_name": "base"},
                "continuous_audio": {"attn_implementation": "flash_attention_3"},
            },
            "preprocessor": {
                "audio_input": "continuous_audio",
                "loss_region": "assistant",
            },
            "trainer": {"max_step": 5},
        }
    )
    OmegaConf.save(native, tmp_path / "full.yaml")
    OmegaConf.update(native, key, value)
    OmegaConf.save(native, tmp_path / "lora.yaml")

    configs = []
    for name in ("full.yaml", "lora.yaml"):
        config = _shared_stats_training(tmp_path, "a")
        config.speechlm_config = str(tmp_path / name)
        configs.append(config)
    with caplog.at_level(logging.WARNING):
        _reuse_stats(tmp_path, *configs)
    assert _warned_settings(caplog) == warned


def test_bagpiper_presets_share_stats_without_a_warning(tmp_path, caplog):
    conf = Path(__file__).resolve().parents[3] / "egs3/bagpiper/speechlm/conf/tuning"
    configs = []
    for name in ("sft", "full", "lora"):
        config = _shared_stats_training(tmp_path, name)
        config.speechlm_config = str(conf / f"{name}.yaml")
        configs.append(config)
    with caplog.at_level(logging.WARNING):
        for trained in configs[1:]:
            _reuse_stats(tmp_path, configs[0], trained)
    assert _warned_settings(caplog) == []


def test_collecting_stats_again_does_not_warn_about_shared_stats(tmp_path, caplog):
    configs = {"training": _shared_stats_training(tmp_path, "a")}
    first, _, _ = resolve_stage_configs(
        _StatsTrainingSystem, ["collect_stats"], configs, {}
    )
    snapshot_config(tmp_path / "stats", "collect_stats", first["collect_stats"])
    configs["training"].hop_length = 128
    with caplog.at_level(logging.WARNING):
        resolve_stage_configs(
            _StatsTrainingSystem, ["collect_stats", "train"], configs, {}
        )
    assert "statistics" not in caplog.text


def test_asr_training_variants_share_stats_and_publish_the_selected_file(tmp_path):
    recipe = Path(__file__).resolve().parents[3] / "egs3/librispeech_100/esp2_asr"
    package = "egs3.TEMPLATE.esp2_asr"
    training = load_and_merge_config(
        recipe / "conf/tuning/training_e_branchformer.yaml",
        "training.yaml",
        package,
        resolve=False,
    )
    publication = load_and_merge_config(
        recipe / "conf/publication.yaml", "publication.yaml", package, resolve=False
    )
    training.exp_tag = "training_a"
    training.recipe_dir = str(tmp_path)
    data_dir = tmp_path / "data" / "data_v1"
    exp_dir = tmp_path / "exp"
    stats_dir = exp_dir / "stats"
    directories = {"data_dir": str(data_dir)}
    first, keys, _ = resolve_stage_configs(
        ASRSystem, ["collect_stats", "train"], {"training": training}, directories
    )
    assert Path(first["collect_stats"].stats_dir) == stats_dir
    snapshot_config(
        stats_dir,
        "collect_stats",
        first["collect_stats"],
        own_keys=keys["collect_stats"],
    )
    (stats_dir / "collect_stats.done").touch()

    training.exp_tag = "training_b"
    training.model.encoder_conf.num_blocks = 6
    second, _, _ = resolve_stage_configs(
        ASRSystem,
        ["train", "pack_model"],
        {"training": training, "publication": publication},
        directories,
    )
    train = second["train"]
    stats_file = stats_dir / "train/feats_stats.npz"
    assert Path(train.exp_dir) == exp_dir / "training_b"
    assert Path(first["train"].exp_dir) == exp_dir / "training_a"
    assert Path(train.data_dir) == data_dir
    assert train.model.encoder_conf.num_blocks == 6
    assert Path(train.model.normalize_conf.stats_file) == stats_file
    assert str(stats_file) in second["pack_model"].pack_model.include

    alternate = stats_dir.with_name("stats_other_frontend")
    alternate_data = data_dir.with_name("data_v2")
    isolated, _, _ = resolve_stage_configs(
        ASRSystem,
        ["collect_stats", "train"],
        {"training": training},
        {"data_dir": str(alternate_data), "stats_dir": str(alternate)},
    )
    assert Path(isolated["collect_stats"].stats_dir) == alternate
    assert Path(isolated["train"].data_dir) == alternate_data
    assert Path(isolated["train"].exp_dir) == exp_dir / "training_b"
    assert Path(isolated["train"].model.normalize_conf.stats_file) == (
        alternate / "train/feats_stats.npz"
    )


def test_child_null_does_not_erase_inherited_parent_value(tmp_path):
    train_dir = tmp_path / "train"
    train_cfgs, _, _ = resolve_stage_configs(
        _TreeSystem,
        ["train"],
        {"training": _training(train_dir), "inference": None, "metrics": None},
        {},
    )
    snapshot_config(train_dir, "train", train_cfgs["train"])

    inference = OmegaConf.create(
        {
            "inference_dir": "${exp_dir}/infer",
            "dataset": {"test": [{"name": "test"}]},
        }
    )
    infer_cfgs, _, _ = resolve_stage_configs(
        _TreeSystem,
        ["infer"],
        {"training": None, "inference": inference, "metrics": None},
        {"exp_dir": str(train_dir)},
    )
    inference_dir = Path(infer_cfgs["infer"].inference_dir)
    snapshot_config(inference_dir, "infer", infer_cfgs["infer"])

    metrics = OmegaConf.create(
        {
            "metrics_dir": "${inference_dir}/metrics",
            "dataset": None,
        }
    )
    resolved, _, _ = resolve_stage_configs(
        _TreeSystem,
        ["measure"],
        {"training": None, "inference": None, "metrics": metrics},
        {"inference_dir": str(inference_dir)},
    )

    assert resolved["measure"].dataset.test[0].name == "test"
