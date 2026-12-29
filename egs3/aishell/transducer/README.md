# AISHELL-1 transducer recipe

Conformer encoder (12 blocks, 256 dims), pruned RNN-T and CTC losses on
characters, with speed perturbation.

## Data Preparation

AISHELL-1 is distributed at <https://www.openslr.org/33/> under Apache 2.0.
Download `data_aishell.tgz`, extract it, and extract the per-speaker archives in
its `wav/` directory so that the waveforms are at
`data_aishell/wav/{train,dev,test}/<speaker>/*.wav`:

```bash
tar -xzf data_aishell.tgz
cd data_aishell/wav && for f in *.tar.gz; do tar -xzf "$f"; done
```

Then, in this directory, the `create_dataset` stage dumps the audio and the
transcript to `audio/aishell_1/` under `$OMNIIO_DUMP_ROOT`:

```bash
. ./path.sh
export OMNIIO_DUMP_ROOT=/path/to/omniio
export AISHELL=/path/holding/data_aishell
python run.py --stages create_dataset \
    --training_config conf/training_pruned_rnnt.yaml
```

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
