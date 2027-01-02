# mini_an4 f5tts recipe

A tiny end-to-end F5-TTS fixture for the ESPnet3 integration test: `ci/test_integration_espnet3.sh` drives a one-batch run through `create_dataset`, `remove_long_short`, `create_token_list`, `collect_stats`, `train`, `infer` and `measure`.
Its model is deliberately small and its scores are meaningless.

## Data Preparation

The recipe uses its own bundled `downloads.tar.gz` archive (AN4, the same corpus as `egs3/mini_an4/esp2_asr`'s); `create_dataset` extracts it and builds the train, validation and test manifests.
No corpus download is needed.
The dataset here resamples the 16 kHz recordings to the model's 24 kHz and, for inference, pairs every test utterance with another one as its voice prompt.

`espnet3 clone` does not copy this archive (it only copies `src/`, `conf/`, `dataset/`, root `*.py` and README files): after cloning, copy `downloads.tar.gz` from this recipe's directory into the cloned directory before running `create_dataset`.

## Commands

Run from this directory:

```bash
. ./path.sh
python run.py \
    --stages create_dataset remove_long_short create_token_list collect_stats \
             train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
```

`infer` downloads the default Vocos vocoder; nothing else is downloaded.
No pretrained model is provided.

## Results

### Tiny F5-TTS (one batch)

- Training configuration: [`conf/training.yaml`](conf/training.yaml), a tiny F5-TTS model trained for one batch.
- Results: not meaningful; the scores only show that every stage ran.
- Published model: none.
