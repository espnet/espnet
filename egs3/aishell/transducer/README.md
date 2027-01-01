# AISHELL-1 transducer recipe

Conformer encoder (12 blocks, 256 dims), pruned RNN-T and CTC losses on
characters, with speed perturbation.

## Data Preparation

AISHELL-1 is distributed at <https://www.openslr.org/33/> under Apache 2.0.
The `create_dataset` stage downloads `data_aishell.tgz` (15.6 GB) into
`download/`, extracts it, and dumps the audio and the transcript to
`audio/aishell_1/` under `$OMNIIO_DUMP_ROOT`:

```bash
. ./path.sh
export OMNIIO_DUMP_ROOT=/path/to/omniio
export AISHELL=/path/holding/data_aishell  # omit to download
python run.py --stages create_dataset \
    --training_config conf/training_pruned_rnnt.yaml
```

A corpus already under `$AISHELL` needs the per-speaker archives of its `wav/`
extracted, so that the waveforms are at
`data_aishell/wav/{train,dev,test}/<speaker>/*.wav`.

Skip the stage if you already have a dump of this layout.

## Commands

Run in this directory after `. ./path.sh`. The transducer losses are Triton
kernels, so training needs a CUDA device and a CUDA build of torch, which
includes `triton`.

```bash
python -m egs3.aishell.transducer.src.token_list  # data/char/tokens.txt
python run.py --stages collect_stats --training_config conf/training_pruned_rnnt.yaml
# A separate call: collect_stats drops the normalization from its config.
python run.py --stages train --training_config conf/training_pruned_rnnt.yaml
python run.py --stages infer measure \
    --training_config conf/training_pruned_rnnt.yaml \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
```

## Results

### RNN-T, 90 epochs

- Training: `conf/training_pruned_rnnt.yaml`
- Inference: `conf/inference.yaml` (label looping with a window of 4 frames)
- Checkpoint: average of the 10 checkpoints with the lowest validation loss
  (`valid.loss.ave_10best.pth`)

| dev CER (%) | test CER (%) |
| --- | --- |
| 5.35 | 5.67 |

One run. Its log is not part of the repository, and no pretrained model is
published.

## Comparison with ESPnet2

[`egs2/aishell/asr1`](../../../egs2/aishell/asr1/README.md) reports no transducer
result. Its E-Branchformer, a CTC/attention model decoded without an LM, has
4.2 % dev and 4.5 % test CER, lower than the 5.35 % and 5.67 % above.
