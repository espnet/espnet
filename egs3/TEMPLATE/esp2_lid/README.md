# ESPnet3 language identification template

## Overview

This template uses `espnet3.systems.esp2_lid.system.ESP2LIDSystem` to train an ESPnet2 language identification model.
It provides the shared default configs and the model card. There is no LID demo yet, so `ESP2LIDSystem.stages` omits the `pack_demo`/`upload_demo` stages.
A corpus recipe adds its `dataset/` package, its `conf/*.yaml` deltas over these defaults (the model, optimizers and dataloader in a training config, the `dataset.test` entries in `inference.yaml` and `metrics.yaml`), and a thin `run.py`; see `egs3/voxlingua107/esp2_lid`.

## Data

A recipe's `dataset/` package holds a `DatasetBuilder` preparing the corpus and a `Dataset` returning `{"speech", "lid_labels"}` items.

Inference runs `Speech2Language` (`espnet3.systems.esp2_lid.src.speech2language.Speech2Language`) on the `speech` field (mono audio at the training `frontend_conf.fs`) and writes the predicted language to `<test_name>/language.scp`, as declared in `conf/inference.yaml`'s `contract`.

## System Features

`ESP2LIDSystem` provides dataset creation, statistics collection, training, inference, measurement, and model packaging stages.
`collect_stats` first writes the speech shapes and the language mappings the category samplers read.

## Metrics

The template's `conf/metrics.yaml` declares two metrics under `espnet3.systems.esp2_lid.metrics`: `Accuracy` and `ClassificationReport`. Both compare the predicted `language` against the test set's own `lid_labels` column (`dataset:lid_labels`).

## Commands

Run from a corpus recipe directory.
Replace `<training_config>` with the recipe-specific path.

```bash
# 1) Build the manifests (run once)
python run.py --stages create_dataset --training_config <training_config>

# 2) Collect feature statistics
python run.py --stages collect_stats --training_config <training_config>

# 3) Train; the ESPnet2 config is saved as exp/<tag>/config.yaml beside the
#    checkpoints, and inference rebuilds the model from it
python run.py --stages train --training_config <training_config>

# 4) Predict the language of the test sets (one row per utterance, in language.scp)
python run.py --stages infer --training_config <training_config> \
    --inference_config conf/inference.yaml

# 5) Score against the test set's own lid_labels
python run.py --stages measure --training_config <training_config> \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml

# 6) Pack and upload the model
python run.py --stages pack_model upload_model \
    --training_config <training_config> --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml --publication_config conf/publication.yaml
```

A packed model loads without the recipe:

```python
from espnet3.publication import InferenceModel

model = InferenceModel.from_pretrained("<hf_repo>")
language = model("speech.wav")["language"]
```
