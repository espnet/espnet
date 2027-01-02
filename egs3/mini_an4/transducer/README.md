# mini_an4 transducer recipe

A fixture for the [transducer system](../../TEMPLATE/transducer/README.md), run
by `ci/test_integration_espnet3.sh`. The transducer losses need a GPU, so CI on
CPU skips it.

## Data Preparation

The data is the fixture of [`../esp2_asr`](../esp2_asr). Copy it into this
directory:

```bash
cp ../esp2_asr/downloads.tar.gz .
```

## Commands

Run in this directory after `. ./path.sh`.

```bash
# RNN-T
python run.py --stages create_dataset train_tokenizer collect_stats \
    --training_config conf/training.yaml
# A separate call: collect_stats drops the normalization from its config.
python run.py --stages train --training_config conf/training.yaml
python run.py --stages infer measure --training_config conf/training.yaml \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
# TDT: use conf/training_tdt.yaml and conf/inference_tdt.yaml
```

## Results

### RNN-T (tiny)

- Training: `conf/training.yaml`
- Inference: `conf/inference.yaml`, from `last.ckpt`

No results: the config trains a tiny model for one batch, to check the pipeline.
No pretrained model is provided.

### TDT (tiny)

- Training: `conf/training_tdt.yaml`
- Inference: `conf/inference_tdt.yaml`, from `valid.loss.ave_1best.pth`

No results, as above.
