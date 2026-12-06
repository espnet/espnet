# ESPnet3 phone recognition (pr) template

## Overview

This template uses `espnet3.systems.pr.system.PRSystem` to score a pretrained
phone recognizer. A phone recognizer's token inventory is the phone set
itself, so this family has no tokenizer or training stage; its declared stages
are `create_dataset`, `infer` and `measure`. Corpus recipes supply the dataset
implementation and the real checkpoint identity; this directory provides the
shared defaults.

## Data

A recipe's dataset class (`dataset/dataset.py`, a `BaseDataset` subclass)
declares the fields each item carries as a class attribute. The TIMIT recipe
uses:

```python
from espnet3.contract import Field

fields = (Field("speech", "audio"), Field("text", "text"))
```

`fields` is declared on the dataset class, not in a configuration file. The
default inference contract in `conf/inference.yaml` resamples input audio to
16 kHz and requires mono input (`channels: 1`).

## System Features

`PRSystem` provides dataset creation, inference and measurement stages against
a pretrained model. It does not extend `ASRSystem`: there is no tokenizer to
train for this family.

## Metrics

The system provides PER and PFER, both scored over IPA transcripts. Bind
`ref` to the dataset's own transcript column and `hyp` to the inference
output; the model's own `tokens` output is not the reference.

```yaml
metrics:
  - metric:
      _target_: espnet3.systems.pr.metrics.per.PER
    inputs:
      ref: dataset:text
      hyp: hyp
  - metric:
      _target_: espnet3.systems.pr.metrics.pfer.PFER
    inputs:
      ref: dataset:text
      hyp: hyp
```

Both metrics need the optional `panphon` dependency (`pip install espnet[pr]`).

## Commands

Run from a corpus recipe directory after configuring its dataset and model.
The recipe's `run.py` uses `launch()` to combine these defaults with
recipe-specific settings.

```bash
python run.py --stages create_dataset --training_config conf/training.yaml
python run.py --stages infer --inference_config conf/inference.yaml
python run.py --stages measure \
  --inference_config conf/inference.yaml \
  --metrics_config conf/metrics.yaml
```

For [TIMIT](../../timit/pr/README.md), no further configuration is required
beyond the `TIMIT`/`TIMIT_OUTPUT` environment variables.
