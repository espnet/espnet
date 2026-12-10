# ESPnet3 SpeechLM template

## Overview

This template uses `espnet3.systems.speechlm.system.SpeechLMSystem` for multimodal speech language modeling (understanding and audio generation). Corpus recipes supply the dataset implementation, native SpeechLM model YAML (`speechlm_config`), and experiment-specific configuration overrides; this directory provides shared defaults for training, inference, measurement, and model publication.

## Data

A recipe prepares training and validation dialogue manifests via its `dataset/` package (`DatasetBuilder` implementing `prepare_source()` and `build()` for `create_dataset`) and exposes an inference `Dataset` subclassing `espnet3.components.data.base_dataset.BaseDataset`.

For native SpeechLM training and length-statistics collection, datasets are referenced with registered or unregistered specifiers in the training configuration:

- Unregistered specifier format: `task:name:data_json[:factor]` (for example, `dialogue:bagpiper_train:data/sft/prepared/train.json`).
- Registered specifier format: `task:name[:factor]`.

For inference, each recipe dataset declares `fields` using `espnet3.contract.Field` matching the configured `contract.inputs`:

- Audio understanding: `prompt` (`text`), `speech` (`audio`), optional `system` (`text`), producing `text` (`text`).
- Audio generation: `prompt` (`text`), optional `system` (`text`), producing `text` (`text`) and `audio` (`audio`).

## System Features

`SpeechLMSystem` provides the following stages:

- `create_dataset`: Download and prepare recipe data via `DatasetBuilder`.
- `collect_stats`: Compute per-example sequence length JSONL files via `espnet3 speechlm prepare-length-stats`.
- `train`: Launch distributed native SpeechLM training (TorchTitan FSDP2/HSDP/PP or DeepSpeed, full fine-tuning or LoRA) via `espnet3 speechlm train`.
- `infer`: Run ESPnet3 inference with `BagpiperInference` (backed by `LocalBagpiper`) and the configured input/output contract.
- `measure`: Compute configured evaluation metrics over inference outputs.
- `pack_model` and `upload_model`: Package an exported checkpoint (`train.yaml` + `model.pt`) and model card into a portable ESPnet3 bundle loadable with `espnet3.publication.InferenceModel.from_pretrained()` / `InferenceModel.from_packed()`, and upload it to Hugging Face Hub.

The training directory contains `train_stage.yaml` with the resolved ESPnet3 stage settings and `train.yaml` with the native SpeechLM configuration used to load the checkpoint. Inference runs live under the selected experiment, and each evaluation writes `measure.yaml` and `metrics.json` under its inference run. Add completed evaluation directories to `pack_model.results` to publish their scores.

Standalone SpeechLM CLI commands are also available under `espnet3 speechlm`:

- `espnet3 speechlm train`
- `espnet3 speechlm inference`
- `espnet3 speechlm export-checkpoint`
- `espnet3 speechlm prepare-length-stats`
- `espnet3 speechlm prepare-audio-lhotse`
- `espnet3 speechlm prepare-dataset-json`

## Metrics

SpeechLM tasks span both audio understanding (text outputs) and audio generation (text + audio outputs), so `conf/metrics.yaml` leaves `metrics: []` by default. Recipes can attach any ESPnet3 metric (for example, text metrics such as WER/CER or custom audio metrics) by binding `inputs:` to `infer` outputs (`text`, `audio`) and dataset reference fields (`dataset:<field>`).

## Commands

Run from a corpus recipe directory (such as [Bagpiper](../../bagpiper/speechlm/README.md)) after configuring its dataset and `speechlm_config`:

```bash
python run.py --stages create_dataset collect_stats \
  --training_config conf/<training>.yaml
python run.py --stages train \
  --training_config conf/<training>.yaml
espnet3 speechlm export-checkpoint \
  --checkpoint-dir exp/<exp_tag>/checkpoints/step_<N> \
  --output exp/<exp_tag>/model.pt
python run.py --stages infer \
  --training_config conf/<training>.yaml \
  --inference_config conf/inference.yaml
python run.py --stages measure \
  --training_config conf/<training>.yaml \
  --inference_config conf/inference.yaml \
  --metrics_config conf/metrics.yaml
python run.py --stages pack_model upload_model \
  --training_config conf/<training>.yaml \
  --inference_config conf/inference.yaml \
  --publication_config conf/publication.yaml
```
