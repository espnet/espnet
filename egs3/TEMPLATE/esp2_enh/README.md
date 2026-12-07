# ESPnet3 speech enhancement template

## Overview

This template uses `espnet3.systems.esp2_enh.system.ESP2EnhSystem` to train an ESPnet2 speech enhancement/separation model (Conv-TasNet and other `espnet2.enh` architectures).
It provides the shared default configs and the model card.
A corpus recipe adds its `dataset/` package, its `conf/*.yaml` deltas over these defaults (the model, optimizers and dataloader in a training config, the `dataset.test` entries in `inference.yaml` and `metrics.yaml`), and a thin `run.py`; see `egs3/vctk_noisy/esp2_enh`.

## Data

A recipe's `dataset/` package holds a `DatasetBuilder` validating or preparing the corpus layout and a `Dataset` returning `{"speech_mix", "speech_ref1", ...}` items, plus `utt_id` in inference mode.
The template's training config loads the recipe's `train` and `valid` splits.

Inference reads the noisy mixture and writes the enhanced waveform as `enhanced`, as declared in `conf/inference.yaml`'s `contract`.

## System Features

`ESP2EnhSystem` provides dataset creation, statistics collection, training, inference, measurement, and model packaging stages.
Inference defaults to `exp/<tag>/last.ckpt`, the link the trainer keeps to the final checkpoint of a run; `conf/publication.yaml` excludes `last.ckpt` and `**/step*.ckpt` from the packed bundle, so publishing needs a retained checkpoint instead (see Commands).

## Metrics

The template's `conf/metrics.yaml` declares three metrics under `espnet3.systems.esp2_enh.metrics`: `SISNR`, `PESQ`, and `STOI`. Each scores the enhanced waveform against the test set's own clean reference (`dataset:speech_ref1`).
`measure` writes the clean reference once as `<test_name>/dataset/speech_ref1.scp` plus wavs, so a rerun does not re-derive it.

## Commands

Run from a corpus recipe directory.
Replace `<training_config>` with the recipe-specific path, for example `conf/training_conv_tasnet.yaml`.

```bash
# 1) Build/validate the manifests (run once)
python run.py --stages create_dataset --training_config <training_config>

# 2) Collect feature statistics
python run.py --stages collect_stats --training_config <training_config>

# 3) Train; the ESPnet2 config is saved as exp/<tag>/config.yaml beside the
#    checkpoints, and inference rebuilds the model from it
python run.py --stages train --training_config <training_config>

# 4) Enhance the test sets (one WAV per utterance, listed in enhanced.scp)
python run.py --stages infer --training_config <training_config> \
    --inference_config conf/inference.yaml

# 5) Score against the test set's own clean references with SI-SNR/PESQ/STOI
python run.py --stages measure --training_config <training_config> \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml

# 6) Pack and upload the model
python run.py --stages pack_model upload_model \
    --training_config <training_config> --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml --publication_config conf/publication.yaml
```

To publish your own trained model, first set `model.model_file` in
`conf/inference.yaml` to the checkpoint you want to publish, then run `infer`,
`measure`, and `pack_model` with that config. Select a retained checkpoint:
the publication template excludes `last.ckpt` and `**/step*.ckpt`.

A packed model loads without the recipe:

```python
from espnet3.publication import InferenceModel

model = InferenceModel.from_pretrained("<hf_repo>")
audio = model("speech.wav")["enhanced"]  # an Audio: audio.array (float32) at audio.rate
```
