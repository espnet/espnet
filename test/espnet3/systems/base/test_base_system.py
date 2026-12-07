import logging

import pytest
from omegaconf import OmegaConf

import espnet3.systems.base.system as sysmod
from espnet3.systems.base.system import BaseSystem
from espnet3.utils.stage_configs import ConfigError


def test_base_system_requires_a_config_to_locate_its_experiment():
    with pytest.raises(ConfigError, match="needs an experiment directory"):
        BaseSystem()


def test_base_system_takes_a_role_config_as_its_own_keyword(tmp_path):
    train_cfg = OmegaConf.create({"exp_dir": str(tmp_path / "exp")})

    system = BaseSystem(training_config=train_cfg)

    assert system.training_config is train_cfg
    assert system.exp_dir == tmp_path / "exp"


def test_base_system_rejects_a_keyword_that_is_not_a_role_config():
    with pytest.raises(TypeError, match="'<role>_config'"):
        BaseSystem(configs={}, trainingconfig=None)


def test_base_system_rejects_args(tmp_path):
    system = BaseSystem(configs={}, exp_dir=tmp_path / "exp")
    with pytest.raises(TypeError):
        system.create_dataset(1)


def test_base_system_require_returns_value():
    config = OmegaConf.create({"save_path": "data/out"})
    value = BaseSystem._get_required_config(config, "save_path", "msg")
    assert value == "data/out"


def test_base_system_require_raises_on_missing_key():
    config = OmegaConf.create({"other": 1})
    with pytest.raises(RuntimeError, match="save_path must be set"):
        BaseSystem._get_required_config(config, "save_path", "save_path must be set")


def test_base_system_require_raises_on_none_config():
    with pytest.raises(RuntimeError, match="section must be set"):
        BaseSystem._get_required_config(None, "section", "section must be set")


def test_base_system_builds_stage_configs_from_configs_kwarg(tmp_path):
    train_cfg = OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
    infer_cfg = OmegaConf.create({"inference_dir": "${exp_dir}/infer"})

    system = BaseSystem(configs={"training": train_cfg, "inference": infer_cfg})

    assert system.stage_configs["train"].exp_dir == str(tmp_path / "exp")
    assert (
        system.stage_configs["infer"].inference_dir == str(tmp_path / "exp") + "/infer"
    )


def test_base_system_explicit_exp_dir_wins_over_a_configs_value(tmp_path):
    train_cfg = OmegaConf.create({"exp_dir": "./ignored"})

    system = BaseSystem(configs={"training": train_cfg}, exp_dir=tmp_path / "exp")

    assert system.exp_dir == tmp_path / "exp"


def test_base_system_raises_config_error_without_any_exp_dir():
    with pytest.raises(ConfigError):
        BaseSystem(configs={})


def test_base_system_collect_stats_passes_its_stage_config(tmp_path, monkeypatch):
    train_cfg = OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
    system = BaseSystem(configs={"training": train_cfg})
    seen = {}

    def fake_collect(cfg):
        seen["cfg"] = cfg

    monkeypatch.setattr(sysmod, "collect_stats", fake_collect)

    system.collect_stats()

    assert seen["cfg"] is system.stage_configs["collect_stats"]


def test_base_system_measure_passes_metrics_and_inference_configs(
    tmp_path, monkeypatch
):
    train_cfg = OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
    infer_cfg = OmegaConf.create({"inference_dir": "${exp_dir}/infer"})
    metrics_cfg = OmegaConf.create({})
    system = BaseSystem(
        configs={
            "training": train_cfg,
            "inference": infer_cfg,
            "metrics": metrics_cfg,
        }
    )
    seen = {}

    def fake_measure(cfg, inference_config=None):
        seen["metrics_cfg"] = cfg
        seen["inference_cfg"] = inference_config
        return {}

    monkeypatch.setattr(sysmod, "measure", fake_measure)

    system.measure()

    assert seen["metrics_cfg"] is system.stage_configs["measure"]
    assert seen["inference_cfg"] is system.stage_configs["infer"]
    # measure has no inference_dir of its own; it inherits infer's.
    assert (
        system.stage_configs["measure"].inference_dir
        == str(tmp_path / "exp") + "/infer"
    )


def test_base_system_invokes_helpers(tmp_path, monkeypatch):
    train_cfg = OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
    infer_cfg = OmegaConf.create({"inference_dir": "${exp_dir}/infer"})
    metrics_cfg = OmegaConf.create({})

    calls = {}

    def fake_collect(cfg):
        calls["collect"] = cfg
        return "collect"

    def fake_train(cfg):
        calls["train"] = cfg
        return "train"

    def fake_infer(cfg):
        calls["infer"] = cfg
        return "infer"

    def fake_metric(cfg, inference_config=None):
        calls["measure"] = cfg
        calls["measure_inference_config"] = inference_config
        return {"metric": 1.0}

    monkeypatch.setattr(sysmod, "collect_stats", fake_collect)
    monkeypatch.setattr(sysmod, "train", fake_train)
    monkeypatch.setattr(sysmod, "infer", fake_infer)
    monkeypatch.setattr(sysmod, "measure", fake_metric)

    system = BaseSystem(
        configs={
            "training": train_cfg,
            "inference": infer_cfg,
            "metrics": metrics_cfg,
        }
    )

    assert system.collect_stats() == "collect"
    assert system.train() == "train"
    assert system.infer() == "infer"
    assert system.measure() == {"metric": 1.0}
    assert calls["collect"] is system.stage_configs["collect_stats"]
    assert calls["train"] is system.stage_configs["train"]
    assert calls["infer"] is system.stage_configs["infer"]


def test_base_system_pack_model_reads_train_infer_and_measure_by_name(
    tmp_path, monkeypatch
):
    train_cfg = OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
    infer_cfg = OmegaConf.create({"inference_dir": "${exp_dir}/infer"})
    metrics_cfg = OmegaConf.create({})
    publication_cfg = OmegaConf.create({"pack_model": {"out_dir": "./pack"}})
    seen = {}

    def fake_pack_model(
        *, training_config, publication_config, inference_config, metrics_config
    ):
        seen["training_config"] = training_config
        seen["publication_config"] = publication_config
        seen["inference_config"] = inference_config
        seen["metrics_config"] = metrics_config
        return "packed"

    monkeypatch.setattr(sysmod, "_pack_model", fake_pack_model)

    system = BaseSystem(
        configs={
            "training": train_cfg,
            "inference": infer_cfg,
            "metrics": metrics_cfg,
            "publication": publication_cfg,
        }
    )

    assert system.pack_model() == "packed"
    assert seen["training_config"] is system.stage_configs["train"]
    # infer's own config only declares inference_dir; exp_dir is inherited
    # from training and must be filtered out of the bundled config.
    assert seen["inference_config"] == OmegaConf.create(
        {"inference_dir": str(tmp_path / "exp") + "/infer"}
    )
    assert "exp_dir" not in seen["inference_config"]
    assert seen["metrics_config"] is system.stage_configs["measure"]
    assert seen["publication_config"] is system.stage_configs["pack_model"]


def test_base_system_pack_model_bundles_no_config_for_a_role_not_given(
    tmp_path, monkeypatch
):
    """A run given no inference config must not bundle one made of training.

    Every stage's resolved config carries the preceding stages' settings, so
    `stage_configs["infer"]` exists even here. Bundling it would write the
    training model into the `conf/inference.yaml` the bundle is loaded back
    through.
    """
    train_cfg = OmegaConf.create(
        {"exp_dir": str(tmp_path / "exp"), "model": {"_target_": "my.TrainModel"}}
    )
    publication_cfg = OmegaConf.create({"pack_model": {"out_dir": "./pack"}})
    seen = {}

    def fake_pack_model(
        *, training_config, publication_config, inference_config, metrics_config
    ):
        seen["inference_config"] = inference_config
        seen["metrics_config"] = metrics_config
        return "packed"

    monkeypatch.setattr(sysmod, "_pack_model", fake_pack_model)

    system = BaseSystem(configs={"training": train_cfg, "publication": publication_cfg})

    assert system.pack_model() == "packed"
    assert system.stage_configs["infer"].model == train_cfg.model
    assert seen["inference_config"] is None
    assert seen["metrics_config"] is None


def test_base_system_pack_model_drops_training_only_keys_from_inference_bundle(
    tmp_path, monkeypatch
):
    """Training-only keys inherited into infer's resolved config must not be
    written into the packed inference config, even when inference's own
    config interpolates into one of them.

    This is the own_keys-based fix for the false-positive the loader's
    bundled-code trust check raised on a leaked ``tokenizer``/``dataset``
    section: ``pack_model`` now writes back only the keys each stage's own
    (unmerged) config actually declared.
    """
    train_cfg = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "dataset": {"_target_": "my.recipe.data.TrainDataset"},
            "tokenizer": {"_target_": "my.recipe.tokenizer.MyTokenizer"},
            "sample_rate": 16000,
        }
    )
    infer_cfg = OmegaConf.create(
        {
            "inference_dir": "${exp_dir}/infer",
            # References a training-only key: must resolve using the
            # inherited value before the top-level-key filter is applied.
            "model": {"sample_rate": "${sample_rate}"},
        }
    )
    publication_cfg = OmegaConf.create({"pack_model": {"out_dir": "./pack"}})
    seen = {}

    def fake_pack_model(
        *, training_config, publication_config, inference_config, metrics_config
    ):
        seen["inference_config"] = inference_config
        return "packed"

    monkeypatch.setattr(sysmod, "_pack_model", fake_pack_model)

    system = BaseSystem(
        configs={
            "training": train_cfg,
            "inference": infer_cfg,
            "publication": publication_cfg,
        }
    )

    assert system.pack_model() == "packed"
    packed = seen["inference_config"]
    # Inherited training-only keys are gone from the bundled config...
    assert "dataset" not in packed
    assert "tokenizer" not in packed
    assert "exp_dir" not in packed
    # ...but infer's own keys survive, with interpolations already resolved
    # against the inherited values.
    assert packed.inference_dir == str(tmp_path / "exp") + "/infer"
    assert packed.model.sample_rate == 16000


def test_base_system_pack_model_keeps_full_config_when_a_stage_has_no_own_keys(
    tmp_path, monkeypatch
):
    """A stage whose config role was never supplied in isolation (so its
    ``own_keys`` entry is empty) bundles its full resolved config, matching
    pre-own_keys behavior - there is nothing stage-specific to filter down
    to.
    """
    train_cfg = OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
    publication_cfg = OmegaConf.create({"pack_model": {"out_dir": "./pack"}})
    seen = {}

    def fake_pack_model(
        *, training_config, publication_config, inference_config, metrics_config
    ):
        seen["inference_config"] = inference_config
        return "packed"

    monkeypatch.setattr(sysmod, "_pack_model", fake_pack_model)

    system = BaseSystem(configs={"training": train_cfg, "publication": publication_cfg})
    # Force an "inference_config" role so pack_model attempts to bundle one,
    # even though no inference role config was supplied: own_keys["infer"]
    # is then empty, and the filter must fall back to the full config.
    system.inference_config = OmegaConf.create({})

    assert system.pack_model() == "packed"
    assert seen["inference_config"] is system.stage_configs["infer"]


def test_base_system_create_dataset_requires_dataset_config(tmp_path):
    train_cfg = OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
    system = BaseSystem(configs={"training": train_cfg})
    with pytest.raises(RuntimeError, match="has no dataset"):
        system.create_dataset()


def test_base_system_create_dataset_prepares_dataset_references(tmp_path, monkeypatch):
    train_cfg = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "recipe_dir": str(tmp_path / "recipe"),
            "create_dataset": {"archive_path": "a.tar.gz"},
            "dataset": {
                "train": [{"data_src": "mini_an4/esp2_asr"}],
                # Same source in valid; dedup means only one prepare run.
                "valid": [{"data_src": "mini_an4/esp2_asr"}],
                "test": None,
            },
        }
    )
    system = BaseSystem(configs={"training": train_cfg})
    calls = []

    class DummyBuilder:
        def is_source_prepared(self, **kwargs):
            calls.append(("is_source_prepared", kwargs))
            return True

        def prepare_source(self, **kwargs):
            calls.append(("prepare_source", kwargs))

        def is_built(self, **kwargs):
            calls.append(("is_built", kwargs))
            return True

        def build(self, **kwargs):
            calls.append(("build", kwargs))

    class DummyModule:
        DatasetBuilder = DummyBuilder

    monkeypatch.setattr(
        sysmod,
        "load_dataset_module",
        lambda data_src=None, recipe_dir=None: DummyModule(),
    )

    assert system.create_dataset() is None
    expected_kwargs = {"archive_path": "a.tar.gz"}
    assert calls == [
        ("is_source_prepared", expected_kwargs),
        ("is_built", expected_kwargs),
    ]


def test_base_system_create_dataset_logs_progress(tmp_path, monkeypatch, caplog):
    train_cfg = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "recipe_dir": str(tmp_path / "recipe"),
            "dataset": {
                "train": [{"data_src": "mini_an4/esp2_asr"}],
                "valid": None,
                "test": None,
            },
        }
    )
    system = BaseSystem(configs={"training": train_cfg})

    class DummyBuilder:
        def is_source_prepared(self, **kwargs):
            return True

        def prepare_source(self, **kwargs):
            return None

        def is_built(self, **kwargs):
            return True

        def build(self, **kwargs):
            return None

    class DummyModule:
        DatasetBuilder = DummyBuilder

    monkeypatch.setattr(
        sysmod,
        "load_dataset_module",
        lambda data_src=None, recipe_dir=None: DummyModule(),
    )

    with caplog.at_level(logging.INFO):
        system.create_dataset()

    assert "starting dataset creation process" in caplog.text
    assert "Ensuring dataset is prepared: mini_an4/esp2_asr" in caplog.text
    assert "Dataset creation completed" in caplog.text


def test_base_system_create_dataset_runs_prepare_and_build_when_needed(
    tmp_path, monkeypatch
):
    train_cfg = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "recipe_dir": str(tmp_path / "recipe"),
            "dataset": {
                "train": [{"data_src": "mini_an4/esp2_asr"}],
                "valid": None,
                "test": None,
            },
        }
    )
    system = BaseSystem(configs={"training": train_cfg})
    calls = []

    class DummyBuilder:
        def is_source_prepared(self, **kwargs):
            calls.append(("is_source_prepared", kwargs))
            return False

        def prepare_source(self, **kwargs):
            calls.append(("prepare_source", kwargs))

        def is_built(self, **kwargs):
            calls.append(("is_built", kwargs))
            return False

        def build(self, **kwargs):
            calls.append(("build", kwargs))

    class DummyModule:
        DatasetBuilder = DummyBuilder

    monkeypatch.setattr(
        sysmod,
        "load_dataset_module",
        lambda data_src=None, recipe_dir=None: DummyModule(),
    )

    assert system.create_dataset() is None
    assert calls == [
        ("is_source_prepared", {}),
        ("prepare_source", {}),
        ("is_built", {}),
        ("build", {}),
    ]


def test_base_system_create_dataset_raises_when_no_dataset_entries(tmp_path):
    train_cfg = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "dataset": {"train": None, "valid": None, "test": None},
        }
    )
    system = BaseSystem(configs={"training": train_cfg})
    with pytest.raises(RuntimeError, match="has no entry"):
        system.create_dataset()


def test_base_system_create_dataset_local_ref_dedup(tmp_path, monkeypatch):
    train_cfg = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "recipe_dir": str(tmp_path / "recipe"),
            "dataset": {
                "train": [{"data_src_args": {"split": "train"}}],
                "valid": [{"data_src_args": {"split": "valid"}}],
                "test": None,
            },
        }
    )
    system = BaseSystem(configs={"training": train_cfg})
    calls = []

    class DummyBuilder:
        def is_source_prepared(self, **kwargs):
            calls.append(("is_source_prepared", kwargs))
            return True

        def prepare_source(self, **kwargs):
            calls.append(("prepare_source", kwargs))

        def is_built(self, **kwargs):
            calls.append(("is_built", kwargs))
            return True

        def build(self, **kwargs):
            calls.append(("build", kwargs))

    class DummyModule:
        DatasetBuilder = DummyBuilder

    monkeypatch.setattr(
        sysmod,
        "load_dataset_module",
        lambda data_src=None, recipe_dir=None: DummyModule(),
    )

    assert system.create_dataset() is None
    # Local entries should be deduplicated and prepared only once.
    assert calls == [
        ("is_source_prepared", {}),
        ("is_built", {}),
    ]


def test_base_system_rejects_subclass_args(tmp_path):
    class CustomSystem(BaseSystem):
        def train(self, *, extra=None):
            return super().train(extra=extra)

    system = CustomSystem(
        configs={"training": OmegaConf.create({"exp_dir": str(tmp_path / "exp")})}
    )
    with pytest.raises(TypeError):
        system.train(extra="oops")
