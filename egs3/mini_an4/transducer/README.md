# mini_an4 transducer recipe

A fixture for the [transducer system](../../TEMPLATE/transducer/README.md).

## Data Preparation

The data is the one of [`../esp2_asr`](../esp2_asr); place its
`downloads.tar.gz` in this directory.

## Commands

```bash
. ./path.sh
# RNN-T
python run.py --stages create_dataset train_tokenizer collect_stats train \
    --training_config conf/training.yaml
python run.py --stages infer measure --training_config conf/training.yaml \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
# TDT: use conf/training_tdt.yaml and conf/inference_tdt.yaml
```

## Results

### RNN-T and TDT (tiny)

No results: each config trains a tiny model for one batch, to check the
pipeline. No pretrained model is provided.
