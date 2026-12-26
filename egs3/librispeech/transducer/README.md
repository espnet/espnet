# LibriSpeech 960h transducer recipe

Conformer encoder, LSTM prediction network and pruned RNN-T or TDT loss with a
CTC loss on the encoder, on 5000 BPE units.

## Data

The configs read the omniio dumps of `train-clean-100`, `train-clean-360`,
`train-other-500`, the dev sets and the test sets under `$OMNIIO_DUMP_ROOT`
(`audio/librispeech/<split>/` and `text/librispeech/<split>/`). This recipe
does not build them. LibriSpeech is distributed at
<https://www.openslr.org/12/> under CC BY 4.0.

## Run

```bash
. ./path.sh
python run.py --stages train_tokenizer collect_stats train \
    --training_config conf/training_pruned_rnnt.yaml
python run.py --stages infer measure \
    --training_config conf/training_pruned_rnnt.yaml \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
```

| Training config | Encoder |
| --- | --- |
| `training_pruned_rnnt.yaml` | 12 blocks, 256 dims |
| `training_pruned_tdt.yaml` | 12 blocks, 256 dims |
| `training_pruned_rnnt_e12_d512_sp.yaml` | 12 blocks, 512 dims, speed perturbation |

## Results

WER / CER (%), average of the 5 best checkpoints.

256 dimensions, 30 epochs:

| Model | Decoding config | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- | --- |
| RNN-T | `inference.yaml` | 3.12 / 1.13 | 8.03 / 3.74 | 3.21 / 1.11 | 7.96 / 3.60 |
| RNN-T | `inference_alsd.yaml` | 3.23 / 1.34 | 7.88 / 3.71 | 3.43 / 1.34 | 7.89 / 3.59 |
| TDT | `inference_tdt.yaml` | 3.28 / 1.17 | 8.51 / 3.92 | 3.41 / 1.17 | 8.33 / 3.67 |

512 dimensions with speed perturbation, 90 epochs
(`training_pruned_rnnt_e12_d512_sp.yaml`):

| Model | Decoding config | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- | --- |
| RNN-T | `inference_wind.yaml` | 2.29 / 0.82 | 5.90 / 2.65 | 2.59 / 0.88 | 5.87 / 2.51 |
