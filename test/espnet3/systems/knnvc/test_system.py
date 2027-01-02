"""Tests for the ESPnet3 VC system stage hooks."""

from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from espnet3.contract.stages import stage_log_dir, stage_names
from espnet3.systems.base.system import BaseSystem
from espnet3.systems.knnvc.system import KNNVCSystem
from test.espnet3.systems.knnvc import fixtures

# ===============================================================
# Test Case Summary
# ===============================================================
#
# prepare_features
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_prepare_features_end_to_end            | Writes one npy per utterance |
# |                          | and one feats.<name>.scp per dataset entry.     |
# | test_prepare_features_requires_config       | Missing config sections      |
# |                                             | raise RuntimeError.          |
# | test_prepare_features_rejects_stage_args    | Stage arguments raise        |
# |                                             | TypeError.                   |
# | test_declared_stages                        | prepare_features sits before |
# |                          | train; no collect_stats, tokenizer or demo stage.|
# | test_stage_log_dir_mapping                  | prepare_features logs go to  |
# |                                             | features_dir.                |
# | test_indices_are_grouped_by_pool            | Utterances reach the runner  |
# |                          | one pool at a time even when the dataset order   |
# |                          | interleaves pools.                               |

FIXTURES = fixtures.__name__


def _training_config(tmp_path, **prepare_overrides):
    prepare_features = {
        "features_dir": str(tmp_path / "features"),
        "dataset": [
            {
                "name": "train",
                "data_src": FIXTURES,
                "data_src_args": {"split": "train"},
            },
            {"name": "dev", "data_src": FIXTURES, "data_src_args": {"split": "dev"}},
        ],
        "encoder": {"_target_": f"{FIXTURES}.DummyEncoder"},
        "prematch": True,
        "topk": 2,
        "device": "cpu",
    }
    prepare_features.update(prepare_overrides)
    return OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "recipe_dir": str(tmp_path),
            "parallel": {"env": "local", "n_workers": 1},
            "prepare_features": prepare_features,
        }
    )


@pytest.mark.execution_timeout(90)  # starts a Dask LocalCluster
def test_prepare_features_end_to_end(tmp_path):
    system = KNNVCSystem(training_config=_training_config(tmp_path))
    system.prepare_features()

    features_dir = tmp_path / "features"
    for name in ("train", "dev"):
        scp = features_dir / f"feats.{name}.scp"
        assert scp.is_file()
        lines = scp.read_text().strip().splitlines()
        assert len(lines) == len(fixtures.UTTERANCES)
        for line in lines:
            feature_name, path = line.split(maxsplit=1)
            assert feature_name.startswith(f"{name}/")
            feats = np.load(path)
            assert feats.dtype == np.float16
            assert feats.shape[1] == fixtures.FEATURE_DIM
        assert (features_dir / "shards" / name / "split.0" / "done").exists()


@pytest.mark.parametrize("missing", ["features_dir", "dataset", "encoder"])
def test_prepare_features_requires_config(tmp_path, missing):
    config = _training_config(tmp_path)
    config.prepare_features.pop(missing)
    system = KNNVCSystem(training_config=config)
    with pytest.raises(RuntimeError, match=missing):
        system.prepare_features()

    system = KNNVCSystem(training_config=OmegaConf.create({"exp_dir": str(tmp_path)}))
    with pytest.raises(RuntimeError, match="prepare_features must be set"):
        system.prepare_features()


def test_prepare_features_rejects_stage_args(tmp_path):
    system = KNNVCSystem(training_config=_training_config(tmp_path))
    with pytest.raises(TypeError, match="does not accept arguments"):
        system.prepare_features("unexpected")


def test_declared_stages():
    names = stage_names(KNNVCSystem)
    assert names == [
        "create_dataset",
        "prepare_features",
        "train",
        "infer",
        "measure",
        "pack_model",
        "upload_model",
    ]
    # The vocoder needs no feature statistics, and the demo UI has no asset
    # type for a reference-utterance set yet.
    base = set(stage_names(BaseSystem))
    assert set(names) - base == {"prepare_features"}
    assert base - set(names) == {"collect_stats", "pack_demo", "upload_demo"}


def test_stage_log_dir_mapping(tmp_path):
    system = KNNVCSystem(training_config=_training_config(tmp_path))
    assert stage_log_dir(system, "prepare_features") == Path(tmp_path / "features")
    assert stage_log_dir(system, "train") == Path(tmp_path / "exp")


@pytest.mark.execution_timeout(90)  # starts a Dask LocalCluster
def test_indices_are_grouped_by_pool(tmp_path, monkeypatch):
    """The runner must receive one pool's utterances at a time.

    ``PrepareFeaturesRunner`` caches the encoded features of a single pool, so
    interleaved indices would re-encode each pool once per utterance. The
    fixture deliberately interleaves pools in dataset order, so index order
    alone is not enough.
    """
    from espnet3.systems.knnvc import system as system_module

    seen = []
    original = system_module.PrepareFeaturesRunner.__call__

    def _record(self, indices, *args, **kwargs):
        seen.append(list(indices))
        return original(self, indices, *args, **kwargs)

    monkeypatch.setattr(system_module.PrepareFeaturesRunner, "__call__", _record)

    config = _training_config(tmp_path)
    for entry in config.prepare_features.dataset:
        entry.data_src_args.interleaved = True
    KNNVCSystem(training_config=config).prepare_features()

    assert seen, "the runner was never called"
    for indices in seen:
        keys = [fixtures.INTERLEAVED_UTTERANCES[i][1] for i in indices]
        # Every pool occupies one contiguous run of the index list.
        runs = [key for pos, key in enumerate(keys) if pos == 0 or key != keys[pos - 1]]
        assert len(runs) == len(set(runs)), f"pools are interleaved: {keys}"


@pytest.mark.execution_timeout(90)  # starts a Dask LocalCluster
def test_prepare_features_resumes_with_same_settings(tmp_path):
    KNNVCSystem(training_config=_training_config(tmp_path)).prepare_features()
    KNNVCSystem(training_config=_training_config(tmp_path)).prepare_features()
    shards = tmp_path / "features" / "shards"
    records = list(shards.glob("*/settings_fingerprint.json"))
    assert len(records) == len(_training_config(tmp_path).prepare_features.dataset)


@pytest.mark.execution_timeout(90)  # starts a Dask LocalCluster
@pytest.mark.parametrize(
    "override", [{"topk": 3}, {"prematch": False}, {"encoder": {"layer": 7}}]
)
def test_prepare_features_refuses_stale_features(tmp_path, override):
    """Changed settings must not silently reuse the shards of the old ones."""
    KNNVCSystem(training_config=_training_config(tmp_path)).prepare_features()
    config = _training_config(tmp_path)
    for key, value in override.items():
        if key == "encoder":
            config.prepare_features.encoder.update(value)
        else:
            config.prepare_features[key] = value
    with pytest.raises(RuntimeError, match="different encoder, prematch, topk"):
        KNNVCSystem(training_config=config).prepare_features()


@pytest.mark.execution_timeout(90)  # starts a Dask LocalCluster
def test_prepare_features_adopts_shards_without_record(tmp_path, caplog):
    """Shards from before the fingerprint existed keep resuming, with a warning."""
    system = KNNVCSystem(training_config=_training_config(tmp_path))
    system.prepare_features()
    for record in (tmp_path / "features" / "shards").glob(
        "*/settings_fingerprint.json"
    ):
        record.unlink()
    system.prepare_features()
    assert "before settings were recorded" in caplog.text


@pytest.mark.execution_timeout(90)  # starts a Dask LocalCluster
def test_prepare_features_keeps_shards_when_the_checkpoint_moves(tmp_path):
    """A local copy of the same WavLM file must not invalidate the features."""
    KNNVCSystem(training_config=_training_config(tmp_path)).prepare_features()
    config = _training_config(tmp_path)
    config.prepare_features.encoder.checkpoint = str(tmp_path / "local-copy.pt")
    KNNVCSystem(training_config=config).prepare_features()


@pytest.mark.execution_timeout(90)  # starts a Dask LocalCluster
def test_prepare_features_checks_each_dataset_entry_on_its_own(tmp_path):
    """Editing one entry must not demand recomputing the others."""
    KNNVCSystem(training_config=_training_config(tmp_path)).prepare_features()
    config = _training_config(tmp_path)
    config.prepare_features.dataset[0].data_src_args.interleaved = True
    with pytest.raises(RuntimeError, match="Delete .*shards") as err:
        KNNVCSystem(training_config=config).prepare_features()
    first = config.prepare_features.dataset[0].get("name")
    assert str(tmp_path / "features" / "shards" / first) in str(err.value)
