# LibriSpeech transducer recipe

The 960h training set: a Conformer encoder, an LSTM prediction network and a
pruned RNN-T or TDT loss with a CTC loss on the encoder, on 5000 BPE units.

## Data Preparation

LibriSpeech is distributed at <https://www.openslr.org/12/> under CC BY 4.0.
The `create_dataset` stage dumps `train-clean-100`, `train-clean-360`,
`train-other-500` and the dev and test sets to omniio blobs under
`$OMNIIO_DUMP_ROOT` (`audio/librispeech/<split>/`, `text/librispeech/<split>/`).
It reads the corpus from `$LIBRISPEECH`, or downloads it into `download/`:

```bash
. ./path.sh
export OMNIIO_DUMP_ROOT=/path/to/omniio
export LIBRISPEECH=/path/to/LibriSpeech  # omit to download
python run.py --stages create_dataset \
    --training_config conf/training_pruned_rnnt.yaml
```

Skip the stage if you already have a dump of this layout.

## Commands

Run in this directory after `. ./path.sh`. The configs set `kernels: true` in
the pruned losses, so training needs a CUDA device and a CUDA build of torch,
which includes `triton`; set `kernels: false` to run the losses in PyTorch.

```bash
python run.py --stages train_tokenizer collect_stats \
    --training_config conf/training_pruned_rnnt.yaml
# A separate call: collect_stats drops the normalization from its config.
python run.py --stages train --training_config conf/training_pruned_rnnt.yaml
python run.py --stages infer measure \
    --training_config conf/training_pruned_rnnt.yaml \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
```

The batches are planned from the lengths in the dump, so `collect_stats` can be
left out. For the other models, replace the configs as listed under Results.

## Results

WER / CER (%). Each model is the average of the 5 checkpoints with the lowest
validation loss (`valid.loss.ave_5best.pth`), which the inference configs load.
The runs used the training config of their section; their logs are
`exp/<config name>/train.log` and are not part of the repository. No pretrained
model is published. The numbers come from development versions of this system
and have not been reproduced with the current code.

### RNN-T, 256 dimensions, 30 epochs

- Training: `conf/training_pruned_rnnt.yaml`
- Inference: `conf/inference.yaml` (label looping)

| Decoding config | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- |
| `inference.yaml` | 3.12 / 1.13 | 8.03 / 3.74 | 3.21 / 1.11 | 7.96 / 3.60 |

### TDT, 256 dimensions, 30 epochs

- Training: `conf/training_pruned_tdt.yaml`
- Inference: `conf/inference_tdt.yaml`

| Decoding config | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- |
| `inference_tdt.yaml` | 3.28 / 1.17 | 8.51 / 3.92 | 3.41 / 1.17 | 8.33 / 3.67 |

### RNN-T, 512 dimensions, speed perturbation, 90 epochs

- Training: `conf/training_pruned_rnnt_e12_d512_sp.yaml`
- Inference: `conf/inference_wind.yaml`

| Decoding config | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- |
| `inference_wind.yaml` | 2.29 / 0.82 | 5.90 / 2.65 | 2.59 / 0.88 | 5.87 / 2.51 |

## Comparison with ESPnet2

The 512-dimension RNN-T next to the Conformer-RNN Transducer of
[`egs2/librispeech/asr1`](../../../egs2/librispeech/asr1/README.md), WER / CER
(%). The ESPnet2 numbers are copied from that README.

| Model | Decoding | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- | --- |
| this recipe | greedy, window of 4 frames | 2.29 / 0.82 | 5.90 / 2.65 | 2.59 / 0.88 | 5.87 / 2.51 |
| ESPnet2 | beam 10, no LM | 2.6 / 0.9 | 6.8 / 3.0 | 2.8 / 0.9 | 6.6 / 2.8 |
| ESPnet2 | beam 10, LM weight 0.4 | 2.2 / 0.8 | 5.7 / 2.7 | 2.4 / 0.9 | 5.6 / 2.5 |

Both encoders are Conformers with 12 blocks of 512 dimensions. This is not a
controlled comparison: besides the framework,

- this recipe trains for 90 epochs, changing the speed of an utterance at random;
  ESPnet2 trains for 25 epochs on three speed-perturbed copies of the data;
- this recipe averages 5 checkpoints and ESPnet2 10;
- the losses differ (pruned RNN-T with a CTC loss here).
