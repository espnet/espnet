"""Real train_tokenizer -> measure -> pack_model -> from_packed pipeline.

Checks two things the own_keys fix (``espnet3/systems/base/system.py``'s
``pack_model``) is meant to guarantee for esp2_asr, each with a real
``ASRSystem`` rather than a synthetic config:

- a later, different-role stage (``measure``) inherits an earlier stage's
  settings (``train_tokenizer``'s trained SentencePiece model) whether the
  pipeline runs in one process or across separate invocations backed only by
  on-disk ``<stage>_resolved.yaml`` snapshots - this is what lets a recipe's
  TER metric reference ``${tokenizer.save_path}`` instead of a hand-typed
  path (see ``egs3/TEMPLATE/esp2_asr/conf/metrics.yaml``);
- ``pack_model`` then drops that inherited, different-role data from the
  bundled configs, so the bundle loads under the default
  ``trust_user_code=False`` instead of raising on a training-only reference
  it never actually leaked.
"""

import sys
from pathlib import Path

from omegaconf import OmegaConf

from espnet3.publication import InferenceModel
from espnet3.systems.base.inference_provider import InferenceProvider
from espnet3.systems.esp2_asr.system import ASRSystem
from espnet3.utils.config_utils import load_and_merge_config
from espnet3.utils.stage_configs import snapshot_config

TOKENIZER_TEXT = ["hello world", "the cat sat", "a dog ran", "hello there"] * 8
PACKAGE = "egs3.TEMPLATE.esp2_asr"


def _write_recipe(recipe_dir: Path) -> Path:
    """Lay out a minimal recipe: a tokenizer text builder and training.yaml."""
    (recipe_dir / "conf").mkdir(parents=True)
    (recipe_dir / "src").mkdir()
    (recipe_dir / "src" / "__init__.py").write_text("", encoding="utf-8")
    (recipe_dir / "src" / "tokenizer_text.py").write_text(
        f"def gather_text():\n    return {TOKENIZER_TEXT!r}\n",
        encoding="utf-8",
    )
    training_path = recipe_dir / "conf" / "training.yaml"
    training_path.write_text(
        "exp_tag: test\n"
        "tokenizer:\n"
        "  vocab_size: 40\n"
        "  character_coverage: 1.0\n"
        "  model_type: bpe\n"
        "  save_path: ${data_dir}/${tokenizer.model_type}_${tokenizer.vocab_size}\n"
        "  text_builder:\n"
        "    func: src.tokenizer_text.gather_text\n",
        encoding="utf-8",
    )
    return training_path


def test_measure_run_standalone_scores_ter_with_the_separately_trained_tokenizer(
    tmp_path, monkeypatch
):
    """TER, given only a metrics config, scores with `train_tokenizer`'s model.

    Nothing hands `measure` the tokenizer directly: it is inherited purely
    through the on-disk `train_tokenizer_resolved.yaml` snapshot, the way a
    real `measure` run days after training would see it.
    """
    recipe_dir = tmp_path / "recipe"
    training_path = _write_recipe(recipe_dir)
    monkeypatch.chdir(recipe_dir)
    monkeypatch.syspath_prepend(str(recipe_dir))

    # Stage 1 ("process" 1): train the tokenizer for real.
    training_config = load_and_merge_config(
        training_path, "training.yaml", default_package=PACKAGE
    )
    system1 = ASRSystem(
        configs={"training": training_config},
        stages_to_run=["train_tokenizer", "train"],
    )
    system1.train_tokenizer()
    tokenizer_cfg = system1.stage_configs["train_tokenizer"].tokenizer
    bpemodel = Path(tokenizer_cfg.save_path) / f"{tokenizer_cfg.model_type}.model"
    assert bpemodel.is_file()
    # A real run also requests `train` (even if, as here, nothing calls the
    # heavy `super().train()`), which snapshots to `exp_dir` - the directory
    # `measure`'s own config already names, and so the one a later standalone
    # `measure` actually discovers; `train_tokenizer`'s own snapshot (under
    # `tokenizer.save_path`) is not on that discovery path at all.
    exp_dir = system1.stage_configs["train"].exp_dir
    snapshot_config(exp_dir, "train", system1.stage_configs["train"])

    # Fabricate what a real `infer` run would have written.
    inference_dir = recipe_dir / "exp" / "test" / "infer"
    test_dir = inference_dir / "test-clean"
    test_dir.mkdir(parents=True)
    (test_dir / "text.scp").write_text("utt1 hello world\n", encoding="utf-8")
    (test_dir / "ref.scp").write_text("utt1 hello there\n", encoding="utf-8")

    # Stage 2 ("process" 2, a fresh ASRSystem): measure only, no
    # training_config at all - `exp_dir` is the only thing tying it to
    # process 1's output.
    metrics_config = OmegaConf.create(
        {
            "exp_dir": str(recipe_dir / "exp" / "test"),
            "inference_dir": str(inference_dir),
            "metrics_dir": str(inference_dir / "metrics"),
            "metrics": [
                {
                    "metric": {
                        "_target_": "espnet3.systems.esp2_asr.metrics.ter.TER",
                        "bpemodel": (
                            "${tokenizer.save_path}/${tokenizer.model_type}.model"
                        ),
                    },
                    "inputs": {"ref": "ref", "hyp": "text"},
                },
            ],
        }
    )
    system2 = ASRSystem(
        configs={"metrics": metrics_config}, stages_to_run=["measure"]
    )
    resolved_measure = system2.stage_configs["measure"]
    # The raw tokenizer section travelled in, unasked for by this process.
    assert resolved_measure.tokenizer.save_path == tokenizer_cfg.save_path
    results = system2.measure()

    ter = results["espnet3.systems.esp2_asr.metrics.ter.TER"]["test-clean"]["TER"]
    assert ter > 0.0  # "hello world" vs "hello there": a real, non-trivial score


def test_packed_bundle_loads_with_trust_user_code_false(tmp_path, monkeypatch):
    """pack_model's own_keys filter keeps a real bundle loadable untrusted.

    `training_config` here names a bundled `src.custom_code.TrainingDataset`
    the way a recipe's real dataset config would; without the own_keys fix,
    that reference leaks into `stage_configs["infer"]`/`["measure"]` (neither
    sets its own `dataset`) and the bundled `conf/inference.yaml` would need
    `trust_user_code=True` to reload, even though inference never uses it.
    """
    recipe_dir = tmp_path / "recipe"
    training_path = _write_recipe(recipe_dir)
    monkeypatch.chdir(recipe_dir)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        monkeypatch.delitem(sys.modules, name, raising=False)

    exp_dir = recipe_dir / "exp" / "test"
    (exp_dir / "src").mkdir(parents=True)
    (exp_dir / "src" / "__init__.py").write_text("", encoding="utf-8")
    (exp_dir / "src" / "custom_code.py").write_text(
        "class TrainingDataset:\n    pass\n", encoding="utf-8"
    )

    training_config = load_and_merge_config(
        training_path, "training.yaml", default_package=PACKAGE
    )
    training_config = OmegaConf.merge(
        training_config,
        {"dataset": {"_target_": "src.custom_code.TrainingDataset"}},
    )

    inference_config = OmegaConf.create(
        {"model": {"_target_": "espnet2.spk.encoder.identity_encoder.IdentityEncoder"}}
    )
    publication_config = OmegaConf.create(
        {"pack_model": {"out_dir": str(exp_dir / "model_pack")}}
    )

    system = ASRSystem(
        configs={
            "training": training_config,
            "inference": inference_config,
            "publication": publication_config,
        },
    )
    # Training's own `dataset` reaches infer only by inheritance; infer sets
    # none of its own.
    assert "dataset" not in system.own_keys["infer"]
    system.pack_model()

    bundle = exp_dir / "model_pack"
    packed = OmegaConf.load(bundle / "conf" / "inference.yaml")
    assert "dataset" not in packed

    def _fake_build(config):
        return lambda speech: f"echo:{speech}"

    monkeypatch.setattr(InferenceProvider, "build_model", staticmethod(_fake_build))

    model = InferenceModel.from_packed(bundle, trust_user_code=False)
    assert model({"speech": "a"}) == "echo:a"
