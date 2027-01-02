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
data/
  data_v1/
    create_dataset.yaml
exp/
  stats/
    collect_stats.yaml
  training_a/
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

The experiment tree groups each inference trial and its evaluations under
the training run. The saved configs record the inputs used by each stage.

A data variation is selected by its `data_dir`. Training runs go under
`exp/` at the recipe root, using `exp_dir: ${recipe_dir}/exp/${exp_tag}`.
The training snapshot records its `data_dir`. Use a distinct training config
name, `exp_tag`, or `--exp-dir` to keep runs for different datasets side by side.

The default `stats_dir` is `${recipe_dir}/exp/stats`. Run `collect_stats`
once for training runs that use the same data subset, frontend,
preprocessing, and tokenizer. When those settings change and affect
statistics or shapes, use a separate `stats_dir` in the training config
or pass the same `--stats-dir exp/stats_b` to both `collect_stats` and `train`.
`train` logs a warning when its data, frontend, preprocessing, or tokenizer
settings differ from those saved in `collect_stats.yaml`.

```bash
# Materialize/select data variation 1.
python run.py --stages create_dataset \
  --data-dir data/data_v1 \
  --training_config conf/training_a.yaml

# Collect statistics once for both training runs.
python run.py --stages collect_stats \
  --data-dir data/data_v1 \
  --training_config conf/training_a.yaml

python run.py --stages train \
  --data-dir data/data_v1 \
  --training_config conf/training_a.yaml

python run.py --stages train \
  --data-dir data/data_v1 \
  --training_config conf/training_b.yaml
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

A saved leaf records its parent directories, so downstream stages can recover
the exact inference and training ancestors. A completed leaf is immutable and
is not rerun. If a metrics run was interrupted before `measure.done` was
written, the same leaf can be retried with the same resolved config:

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
