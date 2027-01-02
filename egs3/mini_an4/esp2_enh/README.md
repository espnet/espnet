# mini_an4 esp2_enh recipe

A tiny end-to-end speech enhancement fixture for the ESPnet3 integration test: `ci/test_integration_espnet3.sh` drives a one-batch run through `create_dataset`, `collect_stats`, `train`, `infer` and `measure`.
Its model is deliberately small and its scores are not benchmark results.

## Data Preparation

The recipe uses the bundled `downloads.tar.gz` archive (AN4); `create_dataset` extracts it and builds the train, validation and test manifests.
No separate download is needed in this checkout.
`espnet3 clone` does not copy this archive (it only copies `src/`, `conf/`, `dataset/`, root `*.py` and README files): after cloning, copy `downloads.tar.gz` from `egs3/mini_an4/esp2_asr/` into the cloned directory before running `create_dataset`.
The dataset here returns `speech_mix` and `speech_ref1`, both waveforms.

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

### Tiny STFT-masking model (one batch)

- Training configuration: [`conf/training.yaml`](conf/training.yaml), a tiny STFT-masking model trained for one batch.
- Results: not meaningful; the scores only show that every stage ran.
- Published model: none.
