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

Run in this directory after `. ./path.sh`. The config sets `kernels: true` in
the pruned loss, so training needs a CUDA device and a CUDA build of torch,
which includes `triton`; set `kernels: false` to run the loss in PyTorch.

```bash
python -m egs3.aishell.transducer.src.token_list  # data/char/tokens.txt
python run.py --stages train --training_config conf/training_pruned_rnnt.yaml
python run.py --stages infer measure \
    --training_config conf/training_pruned_rnnt.yaml \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
```

## Results

### RNN-T, 90 epochs

- Training: `conf/training_pruned_rnnt.yaml`
- Inference: `conf/inference.yaml` (label looping with a window of 4 frames)
- Checkpoint: average of the 5 checkpoints with the lowest validation loss
  (`valid.loss.ave_5best.pth`)

| dev CER (%) | test CER (%) |
| --- | --- |
| 5.21 | 5.72 |

The log of the run is `exp/training_pruned_rnnt/train.log` and is not part of
the repository. No pretrained model is published. The numbers come from a
development version of this system and have not been reproduced with the
current code.

## Comparison with ESPnet2

[`egs2/aishell/asr1`](../../../egs2/aishell/asr1/README.md) reports no transducer
result. Its E-Branchformer, a CTC/attention model decoded without an LM, has
4.2 % dev and 4.5 % test CER, lower than the 5.21 % and 5.72 % above.
