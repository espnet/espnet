# LibriSpeech 100h kNN-VC recipe

This recipe is an **ESPnet3 integration of kNN-VC** ("Voice Conversion With
Just Nearest Neighbors", Matthew Baas, Benjamin van Niekerk and Herman Kamper,
Interspeech 2023). The method, the model design, the training procedure and the
released checkpoints are the original authors' work; this recipe only wires
them into the ESPnet3 stage pipeline. See the acknowledgement and citation at
the end of this preamble.

Any-to-any voice conversion with kNN-VC: frozen WavLM-Large layer-6 features,
k-nearest-neighbours regression as the converter, and a HiFi-GAN vocoder
trained on *prematched* features of `train-clean-100`. Only the vocoder is
trained.

**Acknowledgement and citation.**

All credit for kNN-VC goes to its authors. This recipe reuses:

- the kNN-VC method, training recipe and HiFi-GAN configuration from
  <https://github.com/bshall/knn-vc> (MIT License);
- the WavLM-Large checkpoint (Microsoft, <https://github.com/microsoft/unilm/tree/master/wavlm>)
  and the HiFi-GAN generators trained on (prematched) WavLM features, both
  redistributed by the kNN-VC authors under
  <https://github.com/bshall/knn-vc/releases/tag/v0.1>;
- the WavLM model code, vendored from the kNN-VC repository (which carries it
  over from microsoft/unilm, MIT License) in
  `espnet3/systems/knnvc/src/vendored_wavlm.py`. The model logic is
  unchanged; the two upstream files were merged, their relative import
  resolved, and comments rewrapped to satisfy ESPnet's linters;
- HiFi-GAN (Kong et al., 2020, <https://github.com/jik876/hifi-gan>), used here
  through ESPnet's existing implementation.

Please cite the original paper when using this recipe:

```bibtex
@inproceedings{baas2023knnvc,
  author    = {Matthew Baas and Benjamin van Niekerk and Herman Kamper},
  title     = {Voice Conversion With Just Nearest Neighbors},
  booktitle = {Interspeech},
  year      = {2023},
}
```

Paper: <https://arxiv.org/abs/2305.18975>. Demo page: <https://bshall.github.io/knn-vc/>.

## Data Preparation

Place the corpus under `download/LibriSpeech`, or set the `LIBRISPEECH`
environment variable to an existing LibriSpeech root (`train-clean-100` and
`dev-clean` are required).

- `wavlm_checkpoint` (a TEMPLATE default in both `training.yaml` and
  `inference*.yaml`) accepts a local path; by default the WavLM-Large checkpoint
  is fetched from the kNN-VC GitHub release. Override it in both files when
  using a local copy, since `launch()` only propagates the experiment path
  fields (`exp_tag`/`exp_dir`) between configs.
- `create_dataset` needs `train-clean-100` and `dev-clean`; `infer` alone only
  needs the split it converts, so the pretrained-checkpoint workflow above runs
  with `dev-clean` only. When the corpus is not under `download/`, set
  `LIBRISPEECH`: every stage (`create_dataset`, `prepare_features`, `train`)
  looks it up the same way, whereas `create_dataset.source_dir` reaches only
  the first.
- `prepare_features` honours `parallel:` in the training config and can be
  resumed; finished shards are skipped. On one RTX A6000, `dev-clean`
  (5.4 h, 2703 utterances) takes about 8 minutes including prematching.
- The vocoder trains on all of `train-clean-100` and validates on all of
  `dev-clean`, which is exactly the authors' `data_splits/*.csv`. A
  deterministic utterance-level holdout of `train-clean-100` is available
  instead via `subset: train` / `subset: valid` (+ `valid_ratio`).
- As in the official implementation, reference utterances are silence-trimmed
  with torchaudio's VAD (`vad_trigger_level: 7`, set `0` to disable) and the
  converted waveform is normalized to `tgt_loudness_db` (-16 LUFS). With these
  defaults the espnet3 conversions are numerically identical to the official
  `bshall/knn-vc` code for the released checkpoints.

## Commands

Run the following commands from `egs3/librispeech_100/knnvc/`. `path.sh` puts this checkout on
`PYTHONPATH`.

```bash
. ./path.sh

# 0) Check the corpus is available
python run.py --stages create_dataset --training_config conf/training.yaml

# 1) Precompute prematched WavLM features for train-clean-100 and dev-clean
#    (~38 GB of float16 features; GPU strongly recommended)
python run.py --stages prepare_features --training_config conf/training.yaml

# 2) Train the HiFi-GAN vocoder (the paper uses 2.5M updates)
python run.py --stages train --training_config conf/training.yaml

# 3) Convert 200 dev-clean utterances to other dev-clean speakers
python run.py --stages infer \
    --training_config conf/training.yaml --inference_config conf/inference.yaml
```

### Inference with the authors' checkpoints (no training)

```bash
python run.py --stages infer \
    --training_config conf/training.yaml \
    --inference_config conf/inference_pretrained.yaml
```

Converted audio is written to
`exp/training/inference_pretrained/dev-clean/split.<rank>/wav/<source_utt>_to_<target_spk>.wav`
and listed in `wav.scp`, one line per conversion pair keyed by its `pair_id`.
Nothing else is written: the source transcript for ASR-based scoring is the
dev-clean `text` column, which `measure` reads from the data.

The authors released two generators and both load here without conversion
work on your part:

| `vocoder_checkpoint` | Trained on | |
|---|---|---|
| `prematch_g_02500000.pt` | prematched features | their default, the paper's main system |
| `g_02500000.pt` | plain WavLM features | the non-prematched baseline |

`conf/inference_pretrained.yaml` uses the prematched one; point
`vocoder_checkpoint` at `g_02500000.pt` in the same release to convert with the
other and see what prematching contributes. The `*_do_*.pt` assets alongside
them are discriminator and optimizer states for resuming training at step
2500000, not inference checkpoints.

### Scoring

```bash
python run.py --stages measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
```

`measure` runs VERSA through the `VersaMetric` of the TEMPLATE's
`metrics.yaml`: it transcribes the converted audio `infer` writes to `wav.scp`
with faster-whisper `tiny` and scores it against the source transcript, the
test set's own `text` column (bound as `text: dataset:text`, written to
`dev-clean/dataset/text.scp` on first use, keyed by the same `pair_id`),
reporting `fwhisper_wer`, `fwhisper_cer` and `utmos`. The authors' dev-clean
numbers (6.29% WER and 2.34% CER for the prematched vocoder) come from their
own ASR, so whisper `tiny` is only a rough reference for them; scores are only
comparable across systems scored by the same ASR. Set `model_tag` to a larger
model for numbers to report. VERSA is not on PyPI: install it with
`tools/installers/install_versa.sh` and faster-whisper with VERSA's
`tools/install_fwhisper.sh`.

The paper's third metric, speaker-verification EER, is not implemented. It
needs the target speaker's audio at scoring time; a metric that binds
`dataset:reference_speech` could read it (one artifact per reference
utterance), but none is shipped.

### Publishing

```bash
python run.py --stages pack_model \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --publication_config conf/publication.yaml
```

The bundle carries the averaged generator weights, the recipe's `dataset/`
module and the resolved configs, and is loadable from outside the recipe tree.
Its inference contract uses only built-in kinds (`reference_audio` is one), so
the contract itself needs no user code. The example passes `trust_user_code=True`
because the bundle also carries the recipe's `dataset/` module, which ESPnet3
refuses to import from a bundle unless you trust it:

```python
from espnet3.publication import InferenceModel

model = InferenceModel.from_packed("exp/<tag>/model_pack", trust_user_code=True)
result = model({"speech": source_wav, "reference_speech": [ref_wav, ...]})
converted = result["wav"]
```

Raw `*.ckpt` training states and the prematched feature directory are excluded
from the bundle; regenerate features with `prepare_features`.

### Selecting checkpoints by UTMOS

By default the 3 checkpoints with the lowest validation mel loss are kept and
averaged. Mel loss tracks perceived quality loosely, so the recipe can rank
checkpoints by UTMOS instead. `UTMOSValidationCallback` scores the waveforms
that validation already generates for the mel loss (nothing is synthesized
twice) and logs the mean as `valid/utmos`; ESPnet3 then keeps the top 3 by
UTMOS and averages them into `exp/<tag>/valid.utmos.ave_3best.pth`.

Install [VERSA](https://github.com/wavlab-speech/versa), which is not on PyPI,
into the training environment first (`tools/installers/install_versa.sh`), then
add to the training config:

```yaml
trainer:
  callbacks:
    - _target_: espnet3.systems.knnvc.src.utmos_callback.UTMOSValidationCallback
  check_val_every_n_epoch: 100   # 50 to 100 is recommended
best_model_criterion:
  - - valid/utmos
    - 3
    - max
  - - valid/mel_loss   # keep: inference loads valid.mel_loss.ave_3best.pth
    - 3
    - min
```

Each entry writes its own `valid.<monitor>.ave_3best.pth`. `conf/inference.yaml`
loads `valid.mel_loss.ave_3best.pth`, so keep the mel-loss entry, or set
`vocoder_checkpoint: ${exp_dir}/valid.utmos.ave_3best.pth` in the inference
config to use the UTMOS average instead.

Scoring the 2703 dev-clean utterances took about 45 seconds on one GPU in a
2-epoch smoke test, on top of the validation itself, so validate every 50 to
100 epochs rather than every epoch. Training stops at start-up when VERSA is
missing, instead of after the first validation epoch. The validation set must
use `dataloader.valid.batch_size: 1` (the default here), and only
single-process training is supported.

## Results

### HiFi-GAN vocoder trained on prematched WavLM features

- Training config: `conf/training.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`

`conf/inference.yaml` converts 200 dev-clean utterances with the average of the 3 best
checkpoints by validation mel loss (`valid.mel_loss.ave_3best.pth`), `k=4`.

Voice conversion, scored by `measure` (VERSA: faster-whisper `tiny` WER/CER and
UTMOS) on the 200 dev-clean pairs of `conf/inference.yaml` (seed 1234, `k=4`):

| vocoder | WER | CER | UTMOS |
| --- | --- | --- | --- |
| official `prematch_g_02500000` (`conf/inference_pretrained.yaml`) | 8.46 | 3.30 | 4.005 |
| ours, average of epochs 1400/1500/1700 (the published model) | 8.55 | 3.23 | 4.015 |

Both rows convert the same pairs and are scored by the same ASR, so they compare with
each other; the gap is 0.10 WER, 0.07 CER and 0.010 UTMOS on one run of 200 pairs, which
does not say that either is better. They do not compare with the authors' 6.29% WER and
2.34% CER, which come from their own ASR and evaluation lists. Whisper `tiny` is a weak
ASR chosen so that `measure` runs anywhere: set `model_tag` in the TEMPLATE's
`metrics.yaml` to a larger model for numbers to report. Speaker similarity is not
measured.

UTMOS (VERSA, UTMOS22 strong; higher is better) of the vocoder resynthesizing the
prematched WavLM-Large layer-6 features of each LibriSpeech split. These are
resynthesis scores, **not** voice-conversion outputs.

| split (utterances) | official `prematch_g_02500000` | final (epoch 1800) | mel-loss 3-best average (the default above) | average of epochs 1400/1500/1700 (UTMOS top 3) |
| --- | --- | --- | --- | --- |
| dev-clean (2703) | 3.944 | 3.915 | 3.678 | 3.971 |
| dev-other (2864) | 3.569 | 3.544 | 3.407 | 3.624 |
| test-clean (2620) | 3.946 | 3.949 | 3.669 | 4.003 |
| test-other (2939) | 3.422 | 3.357 | 3.222 | 3.449 |

How these were obtained:

- One run of 1800 epochs on train-clean-100 with `conf/training.yaml`, except for batch
  size 128 on one GPU (the authors use 16), so this is not a hyperparameter-identical
  reproduction.
- Mel loss ranks the checkpoints poorly here: the default 3-best average is clearly the
  lowest column, so consider selecting by UTMOS instead (see "Selecting checkpoints by
  UTMOS" above).
- The last column averages the generators of the epoch-1400, 1500 and 1700 snapshots,
  the three with the highest dev-clean UTMOS among the snapshots scored (epochs 214,
  567 and 600 to 1800 in steps of 100). The snapshots were saved every 100 epochs and
  averaged by hand, not by `UTMOSValidationCallback`. Its dev-clean value is therefore
  optimistic; the other three splits took no part in the selection.

#### Pretrained model

- [`espnet/librispeech_100_knnvc_hifigan`](https://huggingface.co/espnet/librispeech_100_knnvc_hifigan):
  the average of the epoch-1400, 1500 and 1700 generators (last column above).

```python
from espnet3.publication import InferenceModel

model = InferenceModel.from_pretrained(
    "espnet/librispeech_100_knnvc_hifigan", trust_user_code=True
)
result = model({"speech": source_wav, "reference_speech": [ref_wav, ...]})
converted = result["wav"]  # 16 kHz mono; `target_speaker` is an optional cache key
```

`trust_user_code=True` is needed because the bundle ships the recipe's `dataset/`
module (see "Publishing"). The WavLM-Large checkpoint is not in the repository; it is
downloaded from the kNN-VC release on first use.

#### Differences from the official recipe

Kept identical to the official `bshall/knn-vc` code (verified numerically for
the released checkpoints, see the notes above):

- WavLM-Large layer 6 as matching and synthesis features, no waveform
  normalization, hop-aligned padding when preparing vocoder features;
- prematching with `k=4`, cosine distance, pooling the *other utterances of
  the same speaker chapter directory* (`prematch_pool: chapter`), which is what
  the official `prematch_dataset.py` does via `path.parent.rglob` even though
  the paper says "same speaker"; `prematch_pool: speaker` gives the paper's
  description;
- HiFi-GAN V1 generator with the `Linear(1024, 512)` input projection
  (`hifigan/config_v1_wavlm.json`), MSD + MPD discriminators, LSGAN losses,
  feature matching x2, L1 log-mel loss x45 with the same log-mel front end;
- AdamW (lr 2e-4, betas 0.8/0.99), `ExponentialLR(0.999)` per epoch, batch 16,
  7040-sample (22-frame) segments, seed 1234;
- data split: train on all of `train-clean-100`, validate on whole utterances
  of all of `dev-clean` (their `wavlm-hifigan-{train,valid}.csv`);
- inference with `k=4`, VAD-trimmed reference set (trigger level 7), output
  loudness -16 LUFS;
- the discriminator, parameter for parameter (70724591): the five period and
  three scale sub-discriminators of the original HiFi-GAN, including spectral norm
  on the first scale discriminator. `KNNVCVocoderModel` rebuilds the period
  discriminators' output convolution with the official `(3, 1)` kernel, which
  `espnet2.gan_tts.hifigan` cannot express (it derives the kernel as
  `kernel_sizes[1] - 1` and requires an odd `kernel_sizes[1]`); pass
  `official_period_output_kernel: false` for the stock `espnet2` `(2, 1)`.

Differences introduced by the ESPnet3 port:

- Each training step runs a single forward pass: the discriminator is updated
  first and then the generator, as in the official script, but the generator's
  adversarial term is computed against the discriminator *before* its update
  (the official script re-runs the updated discriminator).
- The generator's input convolution is initialized to `normal(0, 0.01)` by
  `HiFiGANGenerator.reset_parameters`; the official `Generator` applies
  `init_weights` to the upsamples, residual blocks and output convolution but
  leaves `conv_pre` at PyTorch's default initialization.
- `conf/inference.yaml` defaults to ESPnet3's average of the 3 best
  checkpoints by validation mel loss, which is also what `pack_model`
  publishes; the authors use the final checkpoint instead. Set
  `vocoder_checkpoint: ${exp_dir}/last.ckpt` to match them exactly.
- Evaluation pairs (`kind: conversion`) are 200 seeded random dev-clean
  source/target-speaker pairs with up to 5 minutes of reference audio; the
  paper's exact evaluation lists are not reproduced. `measure` scores WER and
  CER; the paper's third metric, speaker-verification EER, is not implemented
  (see Scoring).
- The discriminator architecture comes from `espnet2.gan_tts.hifigan` and
  matches the official HiFi-GAN design, but the released discriminator weights
  (`do_*.pt`) were not converted, so fine-tuning from them is not supported.

### Authors' released checkpoint

- Inference config: `conf/inference_pretrained.yaml`
- Metrics config: `conf/metrics.yaml`

Converts with the authors' `prematch_g_02500000.pt` through the same stages; its scores
are the first row of the table above (WER 8.46, CER 3.30, UTMOS 4.005 with whisper
`tiny`). The authors report 6.29% WER and 2.34% CER on dev-clean for this vocoder (their
paper's protocol, with their ASR and evaluation lists); those numbers have not been
reproduced here.

#### Pretrained model

- [`bshall/knn-vc` release v0.1](https://github.com/bshall/knn-vc/releases/tag/v0.1) (`prematch_g_02500000.pt`)
