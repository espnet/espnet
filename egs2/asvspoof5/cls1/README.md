# ASVspoof5 Track 1 Classification Recipe

Bonafide/spoof classification on [ASVspoof 5](https://zenodo.org/records/14498691),
using a frozen WavLM Base frontend (via S3PRL), a Transformer encoder and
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

- Frontend: S3PRL WavLM Base, multilayer features, frozen upstream model.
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

# Train with development validation and 32 data-loading workers.
# Do not pass the statistics-only model_conf override to this stage.
./run.sh --stage 6 --stop_stage 6 --ngpu 1 \
    --cls_stats_dir "${stats_dir}" --cls_args "--num_workers 32"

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

The statistics command uses one job, one GPU and 32 data-loading workers.
These are site-specific execution choices, not universal performance
recommendations. Training uses the same 32-worker override in the command above;
the configuration retains its original four-worker default. All optimization,
batching and model settings are unchanged apart from the WavLM upstream.
The shared stage-7 launcher does not expose inference workers, so the standard
inference command uses the inference module's default of one worker.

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
| Checkpoints, config and training log | exp/cls_wavlm_base_transformer/ |
| Prediction text and probabilities | exp/cls_wavlm_base_transformer/cls_{dev,eval}/ |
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

<!-- ##### ASVSPOOF5: distinguish pretraining conditions and preserve measured results. ##### -->
The default configuration now uses **WavLM Base**, pretrained on the 960-hour
LibriSpeech corpus. WavLM Base+ also uses Libri-Light, which is excluded by the
ASVspoof5 Open condition. Therefore, the Base+ results below are retained as
out-of-condition reference results, not as a challenge-compliant baseline.
See the [WavLM model descriptions](https://github.com/microsoft/UniSpeech/tree/main/WavLM#pre-trained-models)
and [evaluation plan, Section 4.2](https://www.asvspoof.org/file/ASVspoof5___Evaluation_Plan_Phase2.pdf).

WavLM Base training and standard recipe evaluation on dev and the complete eval
set are pending. Results will be added after successful evaluation; the values
below must not be attributed to WavLM Base.

### Environments

The verified Base+ evaluation used:

- Python: 3.12.8
- PyTorch: 2.13.0+cu126
- ESPnet source commit: `9bc42799b8643a7c3233b45f845f7277d68c3811`;
  recipe scoring fixes: `82abd3ccb4d0d6f2d5c4a8f28902000609a80f03`
- Training GPU: one NVIDIA RTX 3090. Evaluation used two GPU shards;
  the GPU model was not recorded in the evaluation log.
- Inference: batch size 1, 32 workers per shard.

### WavLM Base+ reference (outside the Open condition)

| Split | EER (%) | minDCF | CLLR (bits) | actDCF |
| --- | ---: | ---: | ---: | ---: |
| eval | 7.02 | 0.1850 | 2.8834 | 0.1992 |

Matching public files:
[checkpoint](https://huggingface.co/Alphawarheads/espnet-asvspoof5/blob/main/20epoch.pth),
[configuration](https://huggingface.co/Alphawarheads/espnet-asvspoof5/blob/main/config.yaml),
and [model card](https://huggingface.co/Alphawarheads/espnet-asvspoof5).
These files use Base+, not the updated default Base configuration.
Full-precision metrics remain in the scoring output files.

Native CLS metrics on the same predictions:

| Split | Accuracy (%) | mAP (%) | AUC (%) |
| --- | ---: | ---: | ---: |
| eval | 87.25 | 81.77 | 95.05 |

The checkpoint was evaluated on all 680,774 evaluation utterances on 2026-12-05.
Inference used `espnet2.bin.cls_inference` in two GPU shards. An external Slurm
script merged the outputs into the standard prediction directory, then invoked
`run.sh --stage 8 --stop_stage 8` for native and official scoring.
This validates full-set inference and recipe stage-8 scoring, but not the shared
stage-7 launcher. The checkpoint's training run disabled per-epoch validation;
the current standard trainer keeps validation enabled.

For context, the WavLM Base + MHFA single-model result cited in the review is
4.99% EER and 0.141 minDCF on the evaluation set
([Table VI](https://www.vut.cz/www_base/vav_priloha.php?prilohaID=361451&vavID=212047)).
Its classifier differs from this recipe's Transformer, so it is a reference
comparison rather than an otherwise identical experiment.

Download the matching Base+ files with:

~~~bash
hf download Alphawarheads/espnet-asvspoof5 20epoch.pth config.yaml \
    --local-dir pretrained/asvspoof5
~~~

The checkpoint SHA256 is
`52e8315124f806f4012f963c9567de4f079e14afa2eafe0d737037b90b9969d1`.
These files support explicit `cls_inference` arguments as shown in the model
card; they are not an ESPnet model-zoo archive for `--download_model`.
<!-- ##### END RESULTS NOTE ##### -->
