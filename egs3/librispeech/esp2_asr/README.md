# LibriSpeech 960h ASR recipe

Trains on `train-clean-100`, `train-clean-360` and `train-other-500`, validates
on `dev-clean` and `dev-other`, and scores the dev and test sets.

## Data Preparation

`create_dataset` writes each split as an
[omniio](https://github.com/wavlab-speech/omniio) dump. It reads the corpus from
the `LIBRISPEECH` environment variable, and downloads missing splits into
`download/`. The dump goes to `$OMNIIO_DUMP_ROOT`, else `dump/omniio/` in this
directory. A split whose audio and text list the same utterances, all of them,
is only read.

```bash
export LIBRISPEECH=/path/to/LibriSpeech        # optional
export OMNIIO_DUMP_ROOT=/path/to/omniio_dump   # optional
```

## Commands

Run from `egs3/librispeech/esp2_asr/`.

```bash
. ./path.sh
train_config=conf/tuning/training_zipformer_45m.yaml
inference_config=conf/inference.yaml

python run.py --stages create_dataset train_tokenizer --training_config $train_config
python run.py --stages collect_stats --training_config $train_config
python run.py --stages train --training_config $train_config
python run.py --stages infer measure --training_config $train_config \
    --inference_config $inference_config --metrics_config conf/metrics.yaml
```

Run `collect_stats` and `train` as separate commands: `collect_stats` removes
`model.normalize` from the training config it was given.

## Results

One GPU, 70 epochs, one run each, no fixed seed. The 10 best `valid/acc`
checkpoints are averaged into `valid.acc.ave_10best.pth`, which is decoded with
beam 20, `ctc_weight` 0.3 and no language model. No pretrained model is
published.

The numbers come from these runs on a development branch of this code:

| model | experiment directory of the run |
| --- | --- |
| Zipformer | `exp/training_zipformer_45m` |
| E-Branchformer | `exp/training_e_branchformer_45m_scaledadam_warmuplr` |
| Conformer | `exp/training_conformer_45m_scaledadam_warmuplr` |

Their model, optimizer, scheduler and data settings match the configs listed
below. The run configs also logged to Weights & Biases and ran `collect_stats`
with 16 workers. The current configs have not been rerun from scratch.

### Zipformer

- Training config: `conf/tuning/training_zipformer_45m.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`
- Parameters: 49.0 M

| setting | value |
| --- | --- |
| Optimizer | ScaledAdam: `lr` 0.045, `weight_decay` 0, `clipping_scale` 2.0 |
| Scheduler | EdenLR: `steps_per_epoch` 1726, `lr_batches` 7500, `lr_epochs` 3.5, `warmup_steps` 500, `warmup_start` 0.1 |
| Epochs | 70 |
| `batch_bins` | 16000000 |
| Gradient accumulation | 1 |
| Gradient clipping | none in the trainer |

ScaledAdam with the Eden schedule.

| dataset | WER | CER |
| --- | --- | --- |
| dev-clean | 2.34 | 0.78 |
| dev-other | 5.78 | 2.50 |
| test-clean | 2.56 | 0.79 |
| test-other | 5.94 | 2.43 |

### E-Branchformer

- Training config: `conf/tuning/training_e_branchformer_45m_scaledadam.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`
- Parameters: 49.2 M

| setting | value |
| --- | --- |
| Optimizer | ScaledAdam: `lr` 0.022, `weight_decay` 0, `clipping_scale` 2.0 |
| Scheduler | WarmupLR: `warmup_steps` 10000 |
| Epochs | 70 |
| `batch_bins` | 16000000 |
| Gradient accumulation | 1 |
| Gradient clipping | none in the trainer |

Zipformer's learning rate with Eden did not train this encoder, so the config
uses a lower learning rate with a warmup schedule.

| dataset | WER | CER |
| --- | --- | --- |
| dev-clean | 2.53 | 0.87 |
| dev-other | 6.59 | 2.85 |
| test-clean | 2.78 | 0.89 |
| test-other | 6.48 | 2.74 |

### Conformer

- Training config: `conf/tuning/training_conformer_45m_scaledadam.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`
- Parameters: 49.4 M

| setting | value |
| --- | --- |
| Optimizer | ScaledAdam: `lr` 0.03, `weight_decay` 0, `clipping_scale` 2.0 |
| Scheduler | WarmupLR: `warmup_steps` 10000 |
| Epochs | 70 |
| `batch_bins` | 16000000 |
| Gradient accumulation | 1 |
| Gradient clipping | none in the trainer |

Zipformer's learning rate with Eden did not train this encoder, so the config
uses a lower learning rate with a warmup schedule.

| dataset | WER | CER |
| --- | --- | --- |
| dev-clean | 2.76 | 0.94 |
| dev-other | 6.84 | 2.98 |
| test-clean | 2.84 | 0.92 |
| test-other | 6.87 | 2.87 |
