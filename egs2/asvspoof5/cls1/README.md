# ASVspoof5 Track 1 Classification Recipe

Bonafide/spoof classification on [ASVspoof 5](https://zenodo.org/records/14498691),
using a frozen WavLM Base+ frontend (via S3PRL), a Transformer encoder and
the existing ESPnet classification head.

The recipe follows [MELD cls1](../../meld/cls1), including its shell structure
and WavLM/Transformer configuration. Dataset-specific adaptations are marked
with `#####`. This is an initial baseline, not a tuned configuration.

## Dataset

This recipe uses the public-release Track 1 train, development and evaluation
protocols. Track 2, which additionally involves enrollment and speaker
verification, is outside its scope.

| Split | Protocol utterances |
| --- | ---: |
| train | 182,357 |
| dev | 140,950 |
| eval | 680,774 |

Obtain and extract the audio and protocols from the dataset release separately.
Consult its README and license before use. The recipe does not download audio,
copy it, or create new random splits. Extra audio files are ignored: protocol
entries determine membership.

Expected layout:

~~~text
ASVspoof5/
├── flac_T/
├── flac_D/
├── flac_E_eval/
└── ASVspoof5_protocols/
    ├── ASVspoof5.train.tsv
    ├── ASVspoof5.dev.track_1.tsv
    └── ASVspoof5.eval.track_1.tsv
~~~

The preparation script reads utterance IDs and bonafide/spoof labels from the
ten-column public-release protocols. It generates wav.scp, text, utt2spk and
spk2utt. Speaker mappings currently use one pseudo-speaker per utterance;
speaker identity is not an input to this classification task.

## Model

- Frontend: S3PRL WavLM Base+, multilayer features, frozen upstream model.
- Encoder: Transformer, 4 blocks, 128 dimensions, 4 attention heads,
  feed-forward dimension 1024, linear input layer.
- Classification: mean pooling and a linear classification head; two classes.
- Configuration: [conf/train.yaml](conf/train.yaml).

The model structure follows MELD, with dropout 0.1 instead of 0.4.
Existing baseline training settings are retained: batch size 16, 20 epochs,
Adam with learning rate 3e-4, 2000 warmup steps and AMP. Development validation
is enabled. Checkpoint selection currently uses training loss; run.sh defaults
to latest.pth for inference, rather than the selected best checkpoint.

## Installation

Follow the [official ESPnet installation instructions](../../../doc/installation.md)
to create tools/activate_python.sh and install ESPnet with training dependencies.
Kaldi binaries are not required for this ESPnet2 recipe.

Install the task-specific dependencies with the official installers:

~~~bash
cd tools
. ./activate_python.sh
./installers/install_s3prl.sh
./installers/install_torcheval.sh
python3 -c "import numpy, scipy, pandas, s3prl, torcheval"
cd ..
~~~

The official ASVspoof5 evaluation package requires NumPy, SciPy and pandas.
WavLM weights are downloaded by S3PRL into the configured hub directory.
The first official scoring invocation downloads a pinned evaluation package;
subsequent invocations verify and reuse the cached files.

## How to run

From the ESPnet repository root:

~~~bash
. ./tools/activate_python.sh
cd egs2/asvspoof5/cls1

export ASVSPOOF5=/path/to/ASVspoof5
export ASVSPOOF5_PROTOCOLS=/path/to/ASVspoof5/ASVspoof5_protocols
~~~

Replace these paths with your local dataset locations. The shared db.sh preserves
these environment variables. ASVSPOOF5_PROTOCOLS defaults to
ASVSPOOF5/ASVspoof5_protocols when not set.

Run the stages separately:

~~~bash
# Data preparation, audio formatting and class-list generation.
./run.sh --stage 1 --stop_stage 4

# Collect training statistics.
./run.sh --stage 5 --stop_stage 5

# Train for up to 20 epochs. Existing checkpoints in the same experiment resume.
./run.sh --stage 6 --stop_stage 6 --ngpu 1

# Infer on dev and eval, then compute native and official metrics.
./run.sh --stage 7 --stop_stage 8     --gpu_inference true --inference_nj 1     --inference_model latest.pth

# Re-score existing standard prediction files; no training or inference.
./run.sh --stage 8 --stop_stage 8
~~~

Alternatively, ./run.sh runs the full default workflow. Request the appropriate
compute resources from your cluster before executing GPU stages. cmd.sh and
scheduler configuration files retain the official defaults.

## Outputs and evaluation

Default outputs stay inside this recipe:

| Output | Location |
| --- | --- |
| Data manifests and token list | data/ |
| Formatted manifests/audio | dump/ |
| Statistics | exp/cls_stats_16k/ |
| Checkpoints, config and training log | exp/cls_wavlm_transformer/ |
| Prediction text and probabilities | exp/cls_wavlm_transformer/cls_{dev,eval}/ |
| Native CLS metrics | each prediction directory's scoring/metrics |
| Official Track 1 report | each prediction directory's scoring_asvspoof5/track1_result.txt |
| Official evaluation code cache | exp/asvspoof5_official_scoring/ |

Paths can be overridden with --datadir, --dumpdir and --expdir.
The recipe does not depend on a machine-specific runtime directory.

Native CLS scoring reports accuracy, mAP and AUC. The recipe then converts
probabilities to log(P_bonafide)-log(P_spoof) and invokes the unchanged official
evaluation.py entry point for minDCF, EER, CLLR and actDCF.
There is no local implementation of metric calculations.
See [local/SCORING.md](local/SCORING.md) for the pinned source and input formats.
CLLR and actDCF are calibration-sensitive; these baseline scores are uncalibrated.

## Results

The following results were obtained by re-scoring the existing epoch 20 baseline
predictions on all 680,774 evaluation utterances through run.sh stage 8 and the
official ASVspoof5 entry point.

| Split | EER (%) | minDCF | CLLR (bits) | actDCF |
| --- | ---: | ---: | ---: | ---: |
| eval | 7.024373391 | 0.18495160599037502 | 2.883316007 | 0.19919914663257338 |

Native CLS metrics on the same predictions:

| Split | Accuracy (%) | mAP (%) | AUC (%) |
| --- | ---: | ---: | ---: |
| eval | 87.25 | 81.77 | 95.05 |

These are historical baseline results, not a completed clean-checkout retraining
of the current recipe. The historical run disabled per-epoch development
validation; the current shared trainer is unmodified and validation is enabled.
The scoring reproduction used Python 3.12.16 and PyTorch 2.11.0+cu126.
No trained-model download is published yet.

A fresh official tools environment (Python 3.12.8, PyTorch 2.13.0+cu126,
torchaudio 2.11.0+cu126) has passed installation and CUDA checks on a GTX 1080 Ti.
Full real-data training and evaluation in that environment remain to be verified.
