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
train_config=conf/tuning/training_zipformer_scaledadam.yaml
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

### Comparison with egs2

| model | parameters | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- | --- |
| E-Branchformer, egs2 (Adam) | 148.9 M | 2.0 | 4.6 | 2.2 | 4.6 |
| Conformer, egs2 (Adam) | 116.1 M | 2.1 | 5.2 | 2.4 | 5.2 |
| E-Branchformer, Adam | 148.9 M | | | | |
| E-Branchformer, ScaledAdam | 148.9 M | | | | |
| E-Branchformer, MuonAdamW | 148.9 M | | | | |
| Conformer, Adam | 116.1 M | | | | |
| Conformer, ScaledAdam | 116.1 M | | | | |
| Conformer, MuonAdamW | 116.1 M | | | | |
| Zipformer, ScaledAdam | 150.0 M | | | | |

### E-Branchformer, Adam

- Training config: `conf/tuning/training_e_branchformer_adam.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`
- Parameters: 148.9 M

| dataset | WER | Sub | Del | Ins | CER |
| --- | --- | --- | --- | --- | --- |
| dev-clean | | | | | |
| dev-other | | | | | |
| test-clean | | | | | |
| test-other | | | | | |

### E-Branchformer, ScaledAdam

- Training config: `conf/tuning/training_e_branchformer_scaledadam.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`
- Parameters: 148.9 M

| dataset | WER | Sub | Del | Ins | CER |
| --- | --- | --- | --- | --- | --- |
| dev-clean | | | | | |
| dev-other | | | | | |
| test-clean | | | | | |
| test-other | | | | | |

### E-Branchformer, MuonAdamW

- Training config: `conf/tuning/training_e_branchformer_muon.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`
- Parameters: 148.9 M

| dataset | WER | Sub | Del | Ins | CER |
| --- | --- | --- | --- | --- | --- |
| dev-clean | | | | | |
| dev-other | | | | | |
| test-clean | | | | | |
| test-other | | | | | |

### Conformer, Adam

- Training config: `conf/tuning/training_conformer_adam.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`
- Parameters: 116.1 M

| dataset | WER | Sub | Del | Ins | CER |
| --- | --- | --- | --- | --- | --- |
| dev-clean | | | | | |
| dev-other | | | | | |
| test-clean | | | | | |
| test-other | | | | | |

### Conformer, ScaledAdam

- Training config: `conf/tuning/training_conformer_scaledadam.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`
- Parameters: 116.1 M

| dataset | WER | Sub | Del | Ins | CER |
| --- | --- | --- | --- | --- | --- |
| dev-clean | | | | | |
| dev-other | | | | | |
| test-clean | | | | | |
| test-other | | | | | |

### Conformer, MuonAdamW

- Training config: `conf/tuning/training_conformer_muon.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`
- Parameters: 116.1 M

| dataset | WER | Sub | Del | Ins | CER |
| --- | --- | --- | --- | --- | --- |
| dev-clean | | | | | |
| dev-other | | | | | |
| test-clean | | | | | |
| test-other | | | | | |

### Zipformer, ScaledAdam

- Training config: `conf/tuning/training_zipformer_scaledadam.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`
- Parameters: 150.0 M

| dataset | WER | Sub | Del | Ins | CER |
| --- | --- | --- | --- | --- | --- |
| dev-clean | | | | | |
| dev-other | | | | | |
| test-clean | | | | | |
| test-other | | | | | |
