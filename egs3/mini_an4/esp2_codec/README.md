# mini_an4 esp2_codec recipe

A tiny end-to-end codec fixture for the ESPnet3 integration test: `ci/test_integration_espnet3.sh` drives a one-batch EnCodec run through `create_dataset`, `collect_stats`, `train`, `infer` and `measure`.
Its model is deliberately small and its scores are not benchmark results.

## Data Preparation

The recipe uses its own bundled `downloads.tar.gz` archive (AN4, the same corpus as `egs3/mini_an4/esp2_asr`'s); `create_dataset` extracts it and builds the train, validation and test manifests.
No separate download is needed.
The dataset here returns only the waveform.

`espnet3 clone` does not copy this archive (it only copies `src/`, `conf/`, `dataset/`, root `*.py` and README files): after cloning, copy `downloads.tar.gz` from this recipe's directory into the cloned directory before running `create_dataset`.

## Commands

Run from this directory:

```bash
. ./path.sh
python run.py --stages create_dataset collect_stats train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
```

No pretrained model is provided.

## Results

### Tiny EnCodec (one batch)

- Training configuration: [`conf/training.yaml`](conf/training.yaml), a tiny EnCodec trained for one batch.
- Results: not meaningful; the scores only show that every stage ran.
- Published model: none.
