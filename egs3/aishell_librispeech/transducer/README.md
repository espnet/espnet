# AISHELL-1 + LibriSpeech multilingual transducer recipe

One RNN-T model for Mandarin and English: AISHELL-1 (about 150 hours) and as
much LibriSpeech (`train-clean-100` and a fixed 50.3 hours of
`train-clean-360`), with one BPE model of 5000 units and no language tag.

## Data

The omniio dumps of [AISHELL-1](../../aishell/transducer/README.md) and
[LibriSpeech](../../librispeech/transducer/README.md) under
`$OMNIIO_DUMP_ROOT`.

## Run

```bash
. ./path.sh
python run.py --stages train_tokenizer collect_stats train \
    --training_config conf/training_pruned_rnnt.yaml
python run.py --stages infer measure \
    --training_config conf/training_pruned_rnnt.yaml \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
```

The config accumulates two batches per update. Length-sorted batches hold
mostly one language, and with one batch per update the loss did not leave its
initial plateau. The same data did not leave it either with the TDT loss.

## Results

60 epochs, average of the 5 best checkpoints.

| Test set | CER (%) | WER (%) |
| --- | --- | --- |
| AISHELL-1 test | 7.62 | - |
| LibriSpeech test-clean | 2.50 | 6.68 |
| LibriSpeech test-other | 9.05 | 18.59 |
