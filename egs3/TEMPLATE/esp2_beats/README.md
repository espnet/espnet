# ESPnet3 BEATs pre-training template

## Overview

This template uses `espnet3.systems.esp2_beats.system.ESP2BeatsSystem` for
BEATs iterative self-supervised pre-training
([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)), a port of the ESPnet2
`beats.sh` pipeline. Corpus recipes provide the dataset implementation and
keep only overrides in their own `conf/`.

One BEATs *iteration* is selected by `iteration` in the training config:

- Iteration 0 tokenizes the corpus with a seeded random-projection tokenizer
  and trains the encoder on those targets.
- Iteration N > 0 distills a VQ tokenizer from the iteration N-1 encoder
  (`teacher_ckpt_path`), tokenizes the corpus with it, and trains the encoder
  again.

## Data

Each item carries the audio and, for encoder training, its target tokens. A
recipe's dataset class (`dataset/dataset.py`, a `BaseDataset` subclass) sets
`fields` per instance, because `target` only exists once `infer` has written
it:

```python
from espnet3.contract import Field

self.fields = (Field("speech", "audio"),)
if target_path is not None:
    self.fields += (Field("target", "text"),)
```

- `speech` is `audio` (16 kHz mono waveform, `waveform_input: true`) or
  `fbank` (`(num_frames, 128)` features, `waveform_input: false`). The `fbank`
  kind is registered by `espnet3.systems.esp2_beats.src.kinds`; import that
  module in the dataset module.
- `target` is `text`: space-separated token ids read from the index-keyed
  `target.scp` that `infer` writes.

`dataset.test[*].name` in `conf/inference.yaml` must match the target
directories the training config reads (`${target_dir}/<name>/target.scp`), and
each entry must select the same items in the same order as the corresponding
training entry, because targets are keyed by dataset index.

The default inference contract resamples audio to 16 kHz mono and emits
`target`. For `waveform_input: false`, `ESP2BeatsSystem` declares `speech` as
`fbank` instead, so a recipe does not repeat the input mode in its inference
config.

## System Features

The config column lists the roles a stage needs, each passed as
`--<role>_config`.

| Stage | Config roles | What it does |
|---|---|---|
| `create_dataset` | `training` | Builds the recipe manifests. |
| `train_tokenizer` | `train_tokenizer`, `training` | Iteration N > 0: distills the VQ tokenizer and exports `beats_tokenizer_iter<N>.pt`. No-op at iteration 0. |
| `infer` | `inference`, `training` | Writes `target.scp` and `target_shape` per test set. At iteration N > 0 it also needs `train_tokenizer` to locate the tokenizer, unless `model.tokenizer_ckpt_path` is set. |
| `collect_stats` | `training` | Writes `feats_shape`. The statistics do not depend on the iteration, so one run serves all iterations. |
| `train` | `training` | Trains the encoder and exports `beats_encoder_iter<N>.pt`. |
| `measure` | `metrics` | Scores the targets. |
| `pack_model` | `training`, `publication` | Bundles the exported encoder and, at iteration N > 0, `beats_tokenizer_iter<N>.pt` (same `train_tokenizer` rule as `infer`). |
| `upload_model` | `publication` | Uploads the bundle. |

- `fbank_mean`, `fbank_std`, `waveform_input`, `iteration`, and
  `teacher_ckpt_path` are set once in the training config. `ESP2BeatsSystem`
  copies them into the tokenizer training and inference configs, where they
  are `???`, so the encoder, the tokenizer, its teacher, and tokenization
  cannot drift apart.
- The `.pt` exports are written by the `BeatsCheckpointExport` callback
  (`trainer.callbacks` in both training configs) when training ends, from the
  top-K checkpoints of that run.
- Both training configs also list `GcBeforeDataLoaderFork`. It runs
  `gc.collect()` before DataLoader workers are forked, which keeps large
  multi-GPU runs from losing a worker at the first validation pass. A recipe
  that sets its own `trainer.callbacks` replaces the list, so repeat both
  callbacks there.
- The TEMPLATE values are the BEATs base model (paper Table 4) with a
  400K-step budget (`trainer.max_steps`). Recipes that count in epochs of
  their corpus set `max_epochs` and `max_steps: -1`.
- `batch_bins` is per device. ESPnet2 splits a batch across GPUs, so an egs2
  `batch_bins` on N GPUs corresponds to `batch_bins / N` here.

Outputs of iteration `N` with `ssl_tag: base`:

```
exp/stats_base/{train,valid}/feats_shape
exp/beats_iter<N>_base/targets/{train,valid}/{target.scp,target_shape}
exp/beats_iter<N>_base/beats_encoder_iter<N>.pt
exp/beats_tokenizer_iter<N>_base/beats_tokenizer_iter<N>.pt   # N > 0
```

## Metrics

The system provides `CodebookUsage`: how the tokenizer of an iteration uses
its codebook on the targets (usage, entropy in bits, perplexity). It catches a
collapsed tokenizer before an encoder is trained on its targets.

```yaml
metrics:
  - metric:
      _target_: espnet3.systems.esp2_beats.metrics.codebook_usage.CodebookUsage
      codebook_size: 1024
    inputs:
      target: target
```

## Commands

Run from the corpus recipe directory. `run.py` calls `launch()` to combine
this template with recipe-specific overrides. Each stage is its own
invocation: with more than one device, every stage of an invocation runs in
every rank.

```bash
# Iteration 0
python run.py --stages create_dataset \
  --training_config conf/training.yaml
python run.py --stages infer \
  --training_config conf/training.yaml \
  --inference_config conf/inference.yaml
python run.py --stages collect_stats \
  --training_config conf/training.yaml
python run.py --stages train \
  --training_config conf/training.yaml

# Iteration 1 (`training_iter1.yaml` sets `iteration: 1` and
# `teacher_ckpt_path` to the iteration-0 encoder)
python run.py --stages train_tokenizer \
  --training_config conf/training_iter1.yaml \
  --train_tokenizer_config conf/train_tokenizer.yaml
python run.py --stages infer \
  --training_config conf/training_iter1.yaml \
  --train_tokenizer_config conf/train_tokenizer.yaml \
  --inference_config conf/inference.yaml
python run.py --stages train \
  --training_config conf/training_iter1.yaml

# Any iteration: score its targets, then pack and upload the model
python run.py --stages measure \
  --training_config conf/training_iter1.yaml \
  --inference_config conf/inference.yaml \
  --metrics_config conf/metrics.yaml
python run.py --stages pack_model upload_model \
  --training_config conf/training_iter1.yaml \
  --train_tokenizer_config conf/train_tokenizer.yaml \
  --inference_config conf/inference.yaml \
  --metrics_config conf/metrics.yaml \
  --publication_config conf/publication.yaml
```

A packed model loads without the recipe. `InferenceModel` runs the tokenizer
of the packed iteration; the bundle also holds the exported encoder:

```python
from espnet3.publication import InferenceModel

# trust_user_code=True: the tokenizer is an ESPnet3 system backend, which
# bundles load only with trust. Load only bundles whose publisher you trust.
model = InferenceModel.from_pretrained("<hf_repo>", trust_user_code=True)
output = model({"speech": "speech.wav"})  # resampled to 16 kHz mono
print(output["target"])  # token ids separated by spaces, one per patch
```

```python
from huggingface_hub import snapshot_download

from espnet2.beats.encoder import BeatsEncoder

model_dir = snapshot_download("<hf_repo>")
encoder = BeatsEncoder(
    input_size=1,
    beats_ckpt_path=f"{model_dir}/exp/<exp_tag>/beats_encoder_iter<N>.pt",
)
```

See [mini_an4](../../mini_an4/esp2_beats/README.md) for a small runnable
example and [AudioSet](../../audioset/esp2_beats/README.md) for a corpus
recipe.
