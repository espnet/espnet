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

Run the stages separately. Request compute resources from your cluster before
executing these commands; `cmd.sh` and scheduler configuration files retain the
official defaults.

~~~bash
# Data preparation, audio formatting and class-list generation.
./run.sh --stage 1 --stop_stage 4

# ##### ASVSPOOF5: collect shapes without unused global feature statistics. #####
stats_dir=exp/cls_stats_16k_shapes_w32
./run.sh --stage 5 --stop_stage 5 --nj 1 \
    --cls_stats_dir "${stats_dir}" \
    --cls_args "--ngpu 1 --num_workers 32 --model_conf extract_feats_in_collect_stats=false"

# Train with the original configuration, including development validation.
# Do not pass the statistics-only model_conf override to this stage.
./run.sh --stage 6 --stop_stage 6 --ngpu 1 \
    --cls_stats_dir "${stats_dir}"

# Infer on dev and eval, merge predictions, and run native and official scoring.
# Use the epoch 20 checkpoint after the complete 20-epoch training run.
./run.sh --stage 7 --stop_stage 8 \
    --gpu_inference true --inference_nj 1 --inference_model 20epoch.pth

# Re-score existing standard predictions without training or inference.
./run.sh --stage 8 --stop_stage 8
~~~

Stage 5 is the standard ESPnet statistics stage. It writes `speech_shape` and
`label_shape` for the train and development splits; these are used to construct
training batches. This recipe uses utterance MVN, so it does not consume global
feature means and variances. The existing `extract_feats_in_collect_stats=false`
option avoids an unnecessary WavLM forward pass over the dataset while still
producing the required shape files. It is a **stage 5-only** override, not a
change to the training model. Do not use this shortcut if you switch to global
MVN, which requires feature statistics.

The current full-data verification uses one statistics job (`--nj 1`),
`--ngpu 1` and 32 data-loading workers with eight allocated CPU cores. This is a
site-specific execution choice, not a requirement or a universal performance
recommendation. Shape collection still reads and decodes audio, and its speed
depends on storage and CPU resources. Full-data shape collection has completed;
the separate full-data retraining run is still in progress. Training retains
`conf/train.yaml`, including 20 epochs, batch size 16 and four workers.

Reuse the completed statistics directory when restarting stage 6 with the same
data and preprocessing. Statistics are not recomputed at every epoch. Running
`./run.sh` without stage limits starts the default workflow again and does not
apply the statistics-only override above. For this configuration, use the staged
commands shown here.

For unattended cluster execution, submit evaluation with a scheduler dependency
on **successful** training completion (for example, Slurm
`--dependency=afterok:<training_job_id>`). The evaluation job runs the unchanged
stage 7--8 command above; `run.sh` also invokes the ASVspoof5 official scorer.
Slurm job IDs and machine-specific paths are not part of the recipe.

## Outputs and evaluation

Default outputs stay inside this recipe:

| Output | Location |
| --- | --- |
| Data manifests and token list | data/ |
| Formatted manifests/audio | dump/ |
| Statistics | exp/cls_stats_16k/ by default; exp/cls_stats_16k_shapes_w32/ in the commands above |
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

<!-- ##### ASVSPOOF5: verified epoch 20 inference and scoring scope. ##### -->
The historical epoch 20 checkpoint was evaluated again on all 680,774 evaluation
utterances on 2026-12-05. Inference used the official
`espnet2.bin.cls_inference` entry point in two GPU shards, with batch size 1 and
32 data-loading workers per shard. An external Slurm script merged the outputs
into the standard prediction directory, then ran `run.sh --stage 8 --stop_stage 8`
for native CLS metrics and the unchanged official ASVspoof5 scorer.

| Split | EER (%) | minDCF | CLLR (bits) | actDCF |
| --- | ---: | ---: | ---: | ---: |
| eval | 7.024373391 | 0.1849608025882688 | 2.883361802 | 0.1992091569964971 |

Native CLS metrics on the same predictions:

| Split | Accuracy (%) | mAP (%) | AUC (%) |
| --- | ---: | ---: | ---: |
| eval | 87.25 | 81.77 | 95.05 |

This verifies full evaluation-set inference and recipe stage-8 scoring. It does
not establish a full-data run through the shared stage-7 job launcher. The
separate full-data retraining run with development validation is still in
progress; these numbers are from the historical checkpoint, not that new run.
The historical run disabled per-epoch development validation; the current shared
trainer is unmodified and validation is enabled.

The new inference and scoring used Python 3.12.8 and PyTorch 2.13.0+cu126.
Earlier re-scoring of saved predictions gave the same EER and minDCF
0.18495160599037502; the table above reports the fresh inference result.
<!-- ##### END VERIFICATION NOTE ##### -->

<!-- ##### ASVSPOOF5: historical checkpoint and matching configuration. ##### -->
The historical epoch 20 checkpoint, its original saved configuration and a model
card are available at [Alphawarheads/espnet-asvspoof5](https://huggingface.co/Alphawarheads/espnet-asvspoof5).
The repository is currently private and requires authorized Hugging Face access;
it is not yet a public model release. Download the matching files with:

~~~bash
hf download Alphawarheads/espnet-asvspoof5 20epoch.pth config.yaml \
    --local-dir pretrained/asvspoof5
~~~

The checkpoint SHA256 is
`52e8315124f806f4012f963c9567de4f079e14afa2eafe0d737037b90b9969d1`.
These files support explicit `cls_inference` arguments as shown in the model
card; they are not an ESPnet model-zoo archive for `--download_model`.
<!-- ##### END CHECKPOINT NOTE ##### -->
