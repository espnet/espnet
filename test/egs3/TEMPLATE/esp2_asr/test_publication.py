"""ASR publication from saved inference and metrics runs."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from espnet3.publication import InferenceModel
from espnet3.systems.base.inference_provider import InferenceProvider
from espnet3.systems.esp2_asr.system import ASRSystem
from espnet3.utils.stage_configs import resolve_stage_configs, snapshot_config
from espnet3.utils.stages_utils import run_stages

TER_TARGET = "espnet3.systems.esp2_asr.metrics.ter.TER"


def test_pack_saved_siblings_keeps_ter_without_inherited_training_config(
    tmp_path, monkeypatch
):
    sentencepiece = pytest.importorskip("sentencepiece")
    pytest.importorskip("jiwer")
    recipe = tmp_path / "recipe"
    train_dir = recipe / "data" / "exp" / "train"
    train_dir.mkdir(parents=True)
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(["hello world", "hello there", "a cat sat"] * 8),
        model_prefix=str(train_dir / "bpe"),
        model_type="bpe",
        vocab_size=24,
        num_threads=1,
    )
    training = OmegaConf.create(
        {
            "recipe_dir": str(recipe),
            "exp_dir": str(train_dir),
            "dataset": {"_target_": "src.training.TrainingDataset"},
            "tokenizer": {"save_path": str(train_dir), "model_type": "bpe"},
        }
    )
    snapshot_config(train_dir, "train", training)

    def write_hypotheses(system):
        test_dir = Path(system.inference_config.inference_dir) / "test"
        test_dir.mkdir()
        hyp = "hello there" if test_dir.parent.name == "beam5" else "hello world"
        (test_dir / "text.scp").write_text(f"utt1 {hyp}\n", encoding="utf-8")
        (test_dir / "ref.scp").write_text("utt1 hello world\n", encoding="utf-8")

    monkeypatch.setattr(ASRSystem, "infer", write_hypotheses)

    def run(stage, configs, directories):
        resolved, own_keys, _ = resolve_stage_configs(
            ASRSystem, [stage], configs, directories
        )
        system = ASRSystem(configs=configs, resolved_configs=(resolved, own_keys))
        run_stages(system, [stage])

    leaves = []
    for beam in ("beam5", "beam10"):
        infer_dir = train_dir / beam
        run(
            "infer",
            {
                "inference": OmegaConf.create(
                    {"model": {"_target_": "espnet2.bin.asr_inference.Speech2Text"}}
                )
            },
            {"exp_dir": str(train_dir), "inference_dir": str(infer_dir)},
        )
        leaf = infer_dir / "ter"
        run(
            "measure",
            {
                "metrics": OmegaConf.create(
                    {
                        "metrics": [
                            {
                                "metric": {
                                    "_target_": TER_TARGET,
                                    "bpemodel": (
                                        "${tokenizer.save_path}/"
                                        "${tokenizer.model_type}.model"
                                    ),
                                },
                                "inputs": {"ref": "ref", "hyp": "text"},
                            }
                        ]
                    }
                )
            },
            {"inference_dir": str(infer_dir), "metrics_dir": str(leaf)},
        )
        leaves.append(leaf)

    bundle = train_dir / "model_pack"
    run(
        "pack_model",
        {
            "publication": OmegaConf.create(
                {
                    "pack_model": {
                        "out_dir": str(bundle),
                        "meta_dir": str(train_dir / ".publication"),
                        "results": [str(leaf) for leaf in leaves],
                    }
                }
            )
        },
        {"metrics_dir": str(leaves[0])},
    )
    score_files = [bundle / "metrics.json", bundle / "results/01_ter/metrics.json"]
    scores = [
        json.loads(path.read_text(encoding="utf-8"))[TER_TARGET]["test"]["TER"]
        for path in score_files
    ]
    assert scores[0] > 0
    assert scores[1] == 0
    inference = OmegaConf.load(bundle / "conf/inference.yaml")
    metrics = OmegaConf.load(bundle / "conf/metrics.yaml")
    for config in (inference, metrics):
        assert {"tokenizer", "dataset"}.isdisjoint(config.keys())
    bpemodel = OmegaConf.to_container(metrics, resolve=False)["metrics"][0]["metric"][
        "bpemodel"
    ]
    assert bpemodel == "${recipe_dir}/data/exp/train/bpe.model"
    assert (bundle / "data/exp/train/bpe.model").is_file()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        InferenceProvider,
        "build_model",
        staticmethod(lambda config: lambda speech: speech.upper()),
    )
    model = InferenceModel.from_packed(bundle)
    assert model({"speech": "hello"}) == "HELLO"
