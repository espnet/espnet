# mini_an4 esp2_gan_svs recipe

A tiny end-to-end SVS fixture for the ESPnet3 integration test: `ci/test_integration_espnet3.sh` drives a one-batch VISinger 2 run through `create_dataset`, `create_token_list`, `collect_stats`, `train`, `infer` and `measure`.
Its model is deliberately small and its scores are meaningless.

## Data Preparation

The recipe uses its own bundled `downloads.tar.gz` archive (AN4, the same corpus as `egs3/mini_an4/esp2_asr`'s); `create_dataset` extracts it and builds the train, validation and test manifests.
No corpus download is needed.
AN4 is speech, so the dataset makes up the singing inputs: each letter of a transcript is a phoneme and a note, and the letters share the recording's duration equally.

`espnet3 clone` does not copy this archive (it only copies `src/`, `conf/`, `dataset/`, root `*.py` and README files): after cloning, copy `downloads.tar.gz` from this recipe's directory into the cloned directory before running `create_dataset`.

## Commands

Run from this directory:

```bash
. ./path.sh
python run.py \
    --stages create_dataset create_token_list collect_stats train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
```

No pretrained model is provided.
