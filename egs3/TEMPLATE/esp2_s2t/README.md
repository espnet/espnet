# ESPnet3 speech-to-text template

## Overview

This template provides the default configuration for recipes that use
`espnet3.systems.esp2_s2t.system.ESP2S2TSystem`. The system trains and decodes
ESPnet2 S2T models, and the default configs here decode with espnet2's own S2T
`Speech2Text`. The AMI and mini_an4 recipes use the system for multi-talker
ASR with serialized output training (SOT). The system also supports recipes
that train their own vocabulary and decode long recordings, such as OWSM. In SOT, the model
transcribes each utterance group as one sequence, with a speaker-change symbol
between speakers and Whisper timestamps in the text. The SOT code is under
`espnet3/systems/esp2_s2t/src/sot/` and `espnet3/systems/esp2_s2t/metrics/`.
Each corpus recipe provides its own dataset implementation and checkpoint
settings.

## Data

Each item contains an utterance ID, the speech, the target text (`text`), and
the two auxiliary texts of the S2T task (`text_prev` and `text_ctc`). The
dataset class of a recipe (`dataset/dataset.py`, a subclass of `BaseDataset`)
declares these fields as a class attribute. The AMI and mini_an4 recipes both
use the following fields.

```python
from espnet3.contract import Field

fields = (
    Field("utt_id", "text"),
    Field("speech", "audio"),
    Field("text", "text"),
    Field("text_prev", "text"),
    Field("text_ctc", "text"),
)
```

In the SOT recipes, `text` has the Whisper timestamps and the speaker-change
symbols, for example `<|0.00|> hello<|1.20|>????<|0.80|> hi<|1.50|>`. The SOT
preprocessor adds the language and task symbols in front, for example
`<|en|><|transcribe|>`, without `<|notimestamps|>`. It also removes `utt_id`
before training. At inference time, the input is 16 kHz mono speech, and the
output `hyp` is the text of the best hypothesis. In the SOT recipes, `hyp`
keeps its timestamps and speaker-change symbols.

## System Features

The `train_tokenizer` stage trains a SentencePiece model when the training
config has a `tokenizer` block, and keeps the special symbols in
`tokenizer.nlsyms` whole. Without the block, as in the SOT recipes, the stage
does nothing, because the model uses the vocabulary of its pretrained
checkpoint. In the SOT recipes, the `create_dataset` stage writes the Whisper
token list. The `collect_stats` stage keeps the setting `model.normalize:
null`. The base stage removes this setting, so the S2T task would add its
default normalizer. A `global_mvn` normalizer is not built in this stage,
because it loads the statistics that the stage writes. By default, inference uses
`espnet2.bin.s2t_inference.Speech2Text` and `ESP2S2TInferenceRunner`, which
writes the text of the best hypothesis to `hyp`. The SOT recipes use the
`Speech2Text` in `src/sot/s2t_inference.py`, which applies the Whisper
timestamp rules within each speaker block, and `SotInferenceRunner`, which
keeps the timestamps and speaker-change symbols. SOT decoding processes one
utterance group at a time. For recordings longer than one 30 s window,
`S2TLongFormBackend` in `src/longform/` decodes window by window, and
`S2TLongFormInferenceRunner` writes the joined text to `hyp` and the
utterance times to `segments`. All other stages come from `BaseSystem`
unchanged.

## Metrics

The default metric is the WER of `hyp`. For SOT, the system provides four
metrics in `espnet3/systems/esp2_s2t/metrics/`, and each of them is computed
per utterance group: cpWER, DER, speaker-counting accuracy, and WER of the
serialized transcript. Each of them needs the speaker-change symbol that the
checkpoint was trained with, and none of them has a default value. A SOT recipe
binds the reference to the serialized text of the dataset and the hypothesis to
`hyp`, as in the following example.

```yaml
metrics:
  - metric:
      _target_: espnet3.systems.esp2_s2t.metrics.cpwer.UtteranceGroupCpWER
      speaker_change_symbol: "????"
      clean_types: [whisper_en]
    inputs:
      ref: dataset:text
      hyp: hyp
```

For recipes that train their own vocabulary, `metrics/error_rate.py` has the
CER, WER and TER that `egs2/TEMPLATE/s2t1/s2t.sh` reports. They remove the
special symbols in `nlsyms` from both sides before scoring.

## Commands

Run these commands from a corpus recipe directory after you set the data source
and the checkpoint. The `run.py` of the recipe calls `launch()`, which combines
the defaults of this template with the settings of the recipe.

```bash
python run.py --stages create_dataset train_tokenizer collect_stats \
  --training_config conf/training.yaml
python run.py --stages train \
  --training_config conf/training.yaml
python run.py --stages infer measure \
  --training_config conf/training.yaml \
  --inference_config conf/inference.yaml \
  --metrics_config conf/metrics.yaml
```

See [mini_an4](../../mini_an4/esp2_s2t/README.md) for a small runnable example
and [AMI](../../ami/esp2_s2t/README.md) for a full corpus recipe.
