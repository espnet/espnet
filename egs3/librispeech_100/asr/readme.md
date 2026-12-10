# LibriSpeech 100h ASR recipe

Place the corpus under `download/LibriSpeech`, or set the `LIBRISPEECH`
environment variable to an existing LibriSpeech root, before running
`create_dataset`/`train`.

## Quick start

```bash
# 1) Train the default E-Branchformer model
python run.py --stages train \
    --training_config conf/tuning/training_e_branchformer.yaml

# 2) Decode
python run.py --stages infer \
    --training_config conf/tuning/training_e_branchformer.yaml \
    --inference_config conf/inference.yaml

# 3) Score
python run.py --stages measure \
    --training_config conf/tuning/training_e_branchformer.yaml \
    --metrics_config conf/metrics.yaml
```

## Pretrained Models

- [`conf/tuning/training_e_branchformer.yaml`](https://huggingface.co/ms180/librispeech_100h_e_branchformer)

## Lhotse-based training

`conf/train_with_lhotse.yaml` is an alternative training config that reads
LibriSpeech through [Lhotse](https://github.com/lhotse-speech/lhotse) cuts
instead of this recipe's default raw-directory dataset. It points `data_src`
directly at `egs3.librispeech_100.asr.dataset.lhotse_dataset`, so it has no
effect on any other training config here:

```bash
python run.py --stages create_dataset train \
    --training_config conf/train_with_lhotse.yaml
```
