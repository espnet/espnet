# ESPnet3 ASR template

## Overview

This template uses `espnet3.systems.esp2_asr.system.ASRSystem` for an ESPnet2 ASR task. Corpus recipes supply the dataset implementation and configuration overrides; this directory provides shared defaults.

## Data

A recipe's dataset class (`dataset/dataset.py`, a `BaseDataset` subclass) declares the fields each item carries as a class attribute. Both the LibriSpeech 100h and mini_an4 recipes use:

```python
from espnet3.contract import Field

fields = (Field("speech", "audio"), Field("text", "text"))
```

`fields` is declared on the dataset class, not in a configuration file. The default inference contract in `conf/inference.yaml` resamples input audio to 16 kHz (`rate_policy: resample`) and requires mono input: multichannel audio is rejected unless a normalizer such as `mean_channels` or `first_channel` is enabled.

The training configuration selects the ESPnet2 ASR task/model and tokenizer settings. Dataset download, preparation, and caching are recipe-specific.

## System Features

`ASRSystem` provides dataset creation, tokenizer training, statistics collection, training, inference, measurement, and model/demo packaging stages.

## Metrics

The system provides WER, CER, and TER. Bind references to the dataset transcript and hypotheses to inference output. TER scores the model's subword tokens, so it is commented out in the template's `conf/metrics.yaml`; enable it by setting `bpemodel` to the recipe's trained SentencePiece model.

```yaml
metrics:
  - metric:
      _target_: espnet3.systems.esp2_asr.metrics.wer.WER
    inputs:
      ref: dataset:text
      hyp: text
  - metric:
      _target_: espnet3.systems.esp2_asr.metrics.cer.CER
    inputs:
      ref: dataset:text
      hyp: text
```

## Commands

ESPnet3 represents experiment lineage directly in the filesystem. Each concrete
stage instance stores its resolved config in its own output directory:

```text
exp/training_a/
  train.yaml
  inference_beam10/
    infer.yaml
    metrics_wer/
      measure.yaml
      metrics.json
  inference_beam20/
    infer.yaml
    metrics_wer/
      measure.yaml
      metrics.json
```

The directory path is the provenance. There is no separate canonical
`exp_dir/config/infer.yaml` that is replaced when another inference trial is
run.

Run training normally:

```bash
python run.py --stages create_dataset train_tokenizer collect_stats train \
  --training_config conf/training_a.yaml
```

Create independent inference children by selecting the parent training
directory. The inference config filename becomes the default child directory
name:

```bash
python run.py --stages infer \
  --exp_dir exp/training_a \
  --inference_config conf/inference_beam10.yaml

python run.py --stages infer \
  --exp_dir exp/training_a \
  --inference_config conf/inference_beam20.yaml
```

Score a specific inference branch explicitly. A metrics run is a child of that
inference directory:

```bash
python run.py --stages measure \
  --inference_dir exp/training_a/inference_beam10 \
  --metrics_config conf/metrics_wer.yaml
```

A saved leaf is replayable directly; its config records the parent directories,
so the resolver can recover the inference and training ancestors:

```bash
python run.py --stages measure \
  --metrics_dir exp/training_a/inference_beam10/metrics_wer
```

Publication is a selection over completed leaves rather than an implicit final
child of the most recent inference. Put the selected metrics directories in
`publication.yaml`:

```yaml
pack_model:
  results:
    - exp/training_a/inference_beam10/metrics_wer
    - exp/training_a/inference_beam20/metrics_wer
```

The first selected result is copied to bundle-root `metrics.json` for
leaderboard compatibility. Additional selected results are retained under
`results/`.

For [mini_an4](../../mini_an4/esp2_asr/README.md), use
`conf/training_asr_transformer.yaml`; for
[LibriSpeech 100h](../../librispeech_100/esp2_asr/README.md), use
`conf/tuning/training_e_branchformer.yaml`.
