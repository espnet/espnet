# LibriSpeech 960h ASR recipe

Trains on `train-clean-100`, `train-clean-360` and `train-other-500`, validates
on `dev-clean` and `dev-other`, and scores the dev and test sets.

## Data Preparation

`create_dataset` writes each split as an
[omniio](https://github.com/wavlab-speech/omniio) dump. It reads the corpus from
the `LIBRISPEECH` environment variable, and downloads missing splits into
`download/`. The dump goes to `$OMNIIO_DUMP_ROOT`, else `dump/omniio/` in this
directory; a finished split is only read.

```bash
export LIBRISPEECH=/path/to/LibriSpeech        # optional
export OMNIIO_DUMP_ROOT=/path/to/omniio_dump   # optional
```

## Commands

Run from `egs3/librispeech/esp2_asr/`.

```bash
. ./path.sh
train_config=conf/tuning/training_zipformer_45m.yaml
inference_config=conf/inference.yaml   # conf/inference_ctc.yaml for CTC

python run.py --stages create_dataset train_tokenizer --training_config $train_config
python run.py --stages collect_stats --training_config $train_config
python run.py --stages train --training_config $train_config
python run.py --stages infer measure --training_config $train_config \
    --inference_config $inference_config --metrics_config conf/metrics.yaml
```

Run `collect_stats` and `train` as separate commands: `collect_stats` removes
`model.normalize` from the training config it was given.

## Results

One GPU, 70 epochs, one run each, no fixed seed.

| model | optimizer | parameters | training config |
| --- | --- | --- | --- |
| Zipformer | ScaledAdam, Eden | 49.0 M | `conf/tuning/training_zipformer_45m.yaml` |
| Zipformer, CTC | ScaledAdam, Eden | 41.4 M | `conf/tuning/training_zipformer_45m_ctc.yaml` |
| E-Branchformer | ScaledAdam, warmup | 49.2 M | `conf/tuning/training_e_branchformer_45m_scaledadam.yaml` |
| Conformer | ScaledAdam, warmup | 49.4 M | `conf/tuning/training_conformer_45m_scaledadam.yaml` |

WER:

| model | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- |
| Zipformer | 2.34 | 5.78 | 2.56 | 5.94 |
| Zipformer, CTC | 3.20 | 8.31 | 3.45 | 8.38 |
| E-Branchformer | 2.53 | 6.59 | 2.78 | 6.48 |
| Conformer | 2.76 | 6.84 | 2.84 | 6.87 |

CER:

| model | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- |
| Zipformer | 0.78 | 2.50 | 0.79 | 2.43 |
| Zipformer, CTC | 1.21 | 3.84 | 1.23 | 3.75 |
| E-Branchformer | 0.87 | 2.85 | 0.89 | 2.74 |
| Conformer | 0.94 | 2.98 | 0.92 | 2.87 |

The learning rate and Eden schedule used for Zipformer did not train the
E-Branchformer and Conformer encoders, so their configs use a lower learning
rate with a warmup schedule.
