# ESPnet3 singing voice synthesis template

## Overview

This template uses `espnet3.systems.esp2_svs.system.ESP2SVSSystem` to train an ESPnet2 GAN singing voice synthesis model (VISinger 2), as [`egs2/TEMPLATE/svs1`](../../../egs2/TEMPLATE/svs1/README.md) does.
It provides the shared default configs and the model card.
A corpus recipe adds its `dataset/` package, its `conf/*.yaml` deltas over these defaults (the model, preprocessor settings and dataloader in a training config, the `dataset.test` entries in `inference.yaml`), and a thin `run.py`; see `egs3/acesinger/esp2_svs`.
`egs3/mini_an4/esp2_svs` is the integration test.

## Data

A recipe's `dataset/` package holds a `DatasetBuilder` writing the manifests and a `Dataset` returning the phoneme `label` (`(times, phones)`), the music `score` (`(tempo, notes)`), the integer singer id `sids` and the recorded `singing`, plus `utt_id` and `wav_path` in inference mode.
`espnet3.systems.esp2_svs.src.contracts` registers the `svs_label` and `svs_score` kinds these fields are declared with.
The template's training config runs ESPnet2's `SVSPreprocessor`, which aligns the label with the score.
With `write_collected_feats: true`, `collect_stats` also writes each utterance's fbank `feats` and `pitch`, which the recipe's dataset returns for training.

Inference takes `label`, `score` and `sids`, as declared in `conf/inference.yaml`'s `contract`.
`SVSInferenceRunner` hands them to ESPnet2's `SingingGenerate` and returns the waveform as `wav`.

## System Features

`ESP2SVSSystem` provides dataset creation, duration filtering, token-list creation, statistics collection, GAN training, inference, measurement, and model packaging stages.
The model is built by `task` (`espnet3.systems.esp2_svs.task.GANSVSTask`, a copy of the ESPnet2 task), and `train` saves the ESPnet2 config as `exp/<tag>/config.yaml`, from which inference rebuilds the model.
GAN training uses the codec system's trainer: a generator and a discriminator turn per batch with one named optimizer each (`optimizers` / `schedulers` in the training config); `trainer.gan` sets the turn order and the discriminator skip probability.

## Metrics

The template's `conf/metrics.yaml` declares VERSA's `mcd_f0` (MCD, F0 RMSE, F0 correlation) and SingMOS, which score each synthesized utterance against the test set's recording.
`espnet3.systems.esp2_svs.metrics.versa.ShardedVersaMetric` is the shared `VersaMetric` run as `nj` VERSA processes, each scoring a share of the test set.
`measure` needs `versa` (`tools/installers/install_versa.sh`); `mcd_f0` also needs `pysptk` and `fastdtw`.

## Commands

Run from a corpus recipe directory.
Replace `<training_config>` with the recipe-specific path, for example `conf/tuning/train_visinger2.yaml`.

```bash
# 1) Build the wav files and manifests (run once)
python run.py --stages create_dataset --training_config <training_config>

# 2) Filter utterances by duration and build the token list
python run.py --stages remove_long_short create_token_list \
    --training_config <training_config>

# 3) Collect feature statistics
python run.py --stages collect_stats --training_config <training_config>

# 4) Train
python run.py --stages train --training_config <training_config>

# 5) Synthesize the test sets (one WAV per utterance, listed in wav.scp)
python run.py --stages infer --training_config <training_config> \
    --inference_config conf/inference.yaml

# 6) Score against the test set's recordings with VERSA
python run.py --stages measure --training_config <training_config> \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml

# 7) Pack and upload the model
python run.py --stages pack_model upload_model \
    --training_config <training_config> --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml --publication_config conf/publication.yaml
```

A packed model loads without the recipe:

```python
from espnet3.publication import InferenceModel

# `trust_user_code=True` lets the bundle import the SVS contract kinds.
model = InferenceModel.from_pretrained("<hf_repo>", trust_user_code=True)
wav = model({"label": label, "score": score, "sids": 0})["wav"]
```
