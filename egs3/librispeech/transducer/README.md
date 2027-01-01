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

Run in this directory after `. ./path.sh`. The transducer losses are Triton
kernels, so training needs a CUDA device and a CUDA build of torch, which
includes `triton`.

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

WER / CER (%), no LM, one run each. Both models have 91.75M parameters in the
encoder (12 blocks of 512 dimensions), prediction network and joint network.
Each is the average of the 10 checkpoints with the lowest validation loss
(`valid.loss.ave_10best.pth`), after 90 epochs with speed perturbation. The logs
of the runs are not part of the repository, and no pretrained model is
published.

| Loss | Training config | Decoding config | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- | --- | --- |
| pruned RNN-T | `training_pruned_rnnt_e12_d512_sp.yaml` | `inference_beam10_d512.yaml` | 2.57 / 0.89 | 6.67 / 3.01 | 2.83 / 0.96 | 6.67 / 2.89 |
| pruned RNN-T | `training_pruned_rnnt_e12_d512_sp.yaml` | `inference_wind.yaml` | 2.56 / 0.89 | 6.78 / 3.09 | 2.83 / 0.97 | 6.74 / 2.93 |
| pruned TDT | `training_pruned_tdt_e12_d512_sp.yaml` | `inference_tdt_d512.yaml` | 2.95 / 1.02 | 7.34 / 3.34 | 3.05 / 1.01 | 7.37 / 3.24 |

`training_pruned_rnnt.yaml` and `training_pruned_tdt.yaml` are smaller
256-dimensional models, decoded with `inference.yaml` and `inference_tdt.yaml`;
no results of the current code are reported for them.

## Comparison with ESPnet2

The 512-dimensional RNN-T next to the Conformer-RNN Transducer of
[`egs2/librispeech/asr1`](../../../egs2/librispeech/asr1/README.md), WER / CER
(%). The ESPnet2 numbers are copied from that README.

| Model | Decoding | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- | --- |
| this recipe | beam 10, no LM | 2.57 / 0.89 | 6.67 / 3.01 | 2.83 / 0.96 | 6.67 / 2.89 |
| ESPnet2 | beam 10, no LM | 2.6 / 0.9 | 6.8 / 3.0 | 2.8 / 0.9 | 6.6 / 2.8 |
| ESPnet2 | beam 10, LM weight 0.4 | 2.2 / 0.8 | 5.7 / 2.7 | 2.4 / 0.9 | 5.6 / 2.5 |

This is not a controlled comparison: besides the framework, this recipe trains
for 90 epochs, changing the speed of an utterance at random, where ESPnet2
trains on three speed-perturbed copies of the data, and it trains with a pruned
RNN-T loss and a CTC loss.
