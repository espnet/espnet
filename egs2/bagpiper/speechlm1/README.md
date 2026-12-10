<div align="center">

<h1>🎵 Bagpiper</h1>
<h3>Solving Open-Ended Audio Tasks via Rich Captions</h3>
<p><strong>One 8B model for understanding and generating speech, music, sound, and their mixtures.</strong></p>
<p>Carnegie Mellon University · LY Corporation · NVIDIA</p>

<p>
  <a href="https://arxiv.org/abs/2602.05220"><img src="https://img.shields.io/badge/Paper-COLM%202026-b31b1b?style=for-the-badge" alt="Paper: COLM 2026"></a>
  <a href="https://huggingface.co/collections/espnet/bagpiper"><img src="https://img.shields.io/badge/Hugging%20Face-Models%20%26%20Data-ffd21e?style=for-the-badge" alt="Hugging Face models and data"></a>
  <a href="https://bagpiper-web.github.io/"><img src="https://img.shields.io/badge/Demo-Listen%20%26%20Explore-2563eb?style=for-the-badge" alt="Project page and audio demos"></a>
</p>

<p>
  <a href="https://openreview.net/forum?id=FuHs64E3X6">COLM paper</a> ·
  <a href="https://arxiv.org/pdf/2602.05220">PDF</a> ·
  <a href="https://huggingface.co/espnet/bagpiper-sft">Instruction-tuned model</a> ·
  <a href="https://huggingface.co/datasets/espnet/Bagpiper_SFT_Data">SFT dataset</a> ·
  <a href="../../bagpiper_tts/speechlm1/README.md">Bagpiper-TTS</a>
</p>

<p><a href="#how-bagpiper-works">Overview</a> · <a href="#models-and-data">Releases</a> · <a href="#inference">Inference</a> · <a href="#training">Training</a> · <a href="#citation">Citation</a></p>

</div>

Bagpiper connects audio waveforms with **rich captions**: detailed natural-language
descriptions of what is said, how it sounds, and what happens in the acoustic
scene. A caption can describe words, speakers, emotion, prosody, instruments,
sound events, and their relationships. This shared representation supports
open-ended questions and generation requests across audio types.

The [COLM 2026 paper](https://openreview.net/forum?id=FuHs64E3X6) introduces
bidirectional audio–caption pretraining with a **600B-token budget**, followed by
instruction tuning that teaches the model to describe and reason before answering
or generating audio. This directory provides its ESPnet SpeechLM training recipe.

## How Bagpiper works

```mermaid
flowchart LR
    subgraph U[Audio understanding]
        direction LR
        A["Audio + user request"] --> B["Rich caption"] --> C["Reasoning"] --> D["Text answer"]
    end
    subgraph G[Audio generation]
        direction LR
        E["User request"] --> F["Planning"] --> H["Rich caption"] --> I["Speech · music · sound"]
    end
    classDef input fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef caption fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef reasoning fill:#fef3c7,stroke:#d97706,color:#451a03
    classDef output fill:#dcfce7,stroke:#16a34a,color:#052e16
    class A,E input
    class B,H caption
    class C,F reasoning
    class D,I output
```

These are two directions of **one end-to-end model**. Bagpiper-Base learns
`audio ↔ rich caption`; the general SFT model adds instruction following and
the caption-then-process workflow shown above.

| Capability | What to explore on the [demo page](https://bagpiper-web.github.io/) |
| --- | --- |
| **Understand audio** | Transcribe speech, answer questions, and reason about delivery, music, sound events, and scene context. |
| **Generate audio** | Describe speech, music, environmental sounds, or combinations of them in a natural-language request. |
| **Compose scenes** | Explore examples combining dialogue, singing, background music, and effects. |
| **Inspect the caption** | Read the intermediate description and planning alongside the audio examples. |

### Architecture

| Component | Configuration |
| --- | --- |
| Language backbone and tokenizer | [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) |
| Audio input | [Qwen3-Omni audio encoder](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct), connected through an adaptor |
| Audio output | [X-Codec](https://huggingface.co/hf-audio/xcodec-hubert-general), eight delay-interleaved token streams |
| Sequence interface | Interleaved text and audio, modeled with next-token prediction |

### Selected paper results

The following results evaluate the **general SFT model** in Table 5 of the paper;
they are separate from the pretrained Base probes and were not rerun by this recipe.

| Benchmark | Metric | Bagpiper |
| --- | --- | ---: |
| LibriSpeech test-clean | Word error rate ↓ | **2.5%** |
| MMAU-Mini | Accuracy ↑ | **74.5%** |
| MMAU | Accuracy ↑ | **73.1%** |
| MMAR | Accuracy ↑ | **57.0%** |

See the [paper](https://arxiv.org/abs/2602.05220) for evaluation protocols, Base
probes, generation comparisons, and ablations. The
[audio gallery](https://bagpiper-web.github.io/) showcases the open-ended
generation behavior beyond these understanding benchmarks.

## Models and data

All releases are grouped in the [ESPnet Bagpiper collection](https://huggingface.co/collections/espnet/bagpiper).

| Release | Use it for | Native weight file |
| --- | --- | --- |
| [Bagpiper-Base](https://huggingface.co/espnet/bagpiper) | Audio–caption mapping and downstream fine-tuning initialization | `base.pt` |
| [Bagpiper SFT](https://huggingface.co/espnet/bagpiper-sft) | Open-ended audio understanding and generation | `model.pt` |
| [Bagpiper-TTS SFT](https://huggingface.co/espnet/bagpiper-tts-sft) | Natural-language-guided speech synthesis; see the [TTS recipe](../../bagpiper_tts/speechlm1/README.md) | `model.pt` |
| [Bagpiper SFT Data](https://huggingface.co/datasets/espnet/Bagpiper_SFT_Data) | Generation and understanding conversations | Parquet dataset |

The model repositories include checkpoint-compatible YAML configurations.
Published `.pt` files contain model weights under `module`; training produces
PyTorch Distributed Checkpoint (**DCP**) directories with resume state. Native
ESPnet inference reads a single `.pt` file. Export a trained DCP before inference
or conversion for vLLM.

## Inference

For a first look, [listen to the demos](https://bagpiper-web.github.io/).
To run the model locally, activate the environment from the
[SpeechLM installation guide](../../../espnet2/speechlm/INSTALL.md).

### Native ESPnet

Run from the **ESPnet repository root**. Download the instruction-tuned model:

```bash
hf download espnet/bagpiper-sft --local-dir models/bagpiper-sft
```

Prepare a SpeechLM `dialogue` dataset manifest at `/path/to/requests.json` with
the user requests and, for understanding, input audio. The dialogue reader expects
JSONL rows with `example_id` and `messages`, where each message is
`[role, modality, content]`. For audio messages, `content` is a local audio-file
path. Use the manifest format in [Setup and inputs](#setup-and-inputs).
The [model card](https://huggingface.co/espnet/bagpiper-sft) describes the
released configurations. For text-then-audio generation:

From the recipe directory, which takes the published weights straight
through without an export step. `run.sh` resolves relative paths from
the recipe directory, so the download directory is given in full here:

```bash
./run.sh --stage 5 \
    --train-config /path/to/bagpiper-sft/train_stage3_qwen3_base.yaml \
    --inference-config /path/to/bagpiper-sft/inference_audio.yaml \
    --export-path /path/to/bagpiper-sft/model.pt \
    --test-unregistered-specifier "dialogue:demo:/path/to/requests.json" \
    --inference-output-dir exp/bagpiper-demo
```

Or call the module directly, from the repository root:

```bash
python -m espnet2.speechlm.bin.inference \
    --train-config models/bagpiper-sft/train_stage3_qwen3_base.yaml \
    --inference-config models/bagpiper-sft/inference_audio.yaml \
    --model-checkpoint models/bagpiper-sft/model.pt \
    --test-unregistered-specifier "dialogue:demo:/path/to/requests.json" \
    --output-dir exp/bagpiper-demo
```

For audio understanding and text answers, use `inference_text.yaml` with an
audio-containing dialogue manifest. The decoder writes text results and generated
WAV files under the output directory. Native inference requires CUDA; the default
is one worker on one GPU. The released generation configuration enforces text
followed by audio and uses classifier-free guidance (`cfg: 3`) for audio.

### vLLM serving

The [ESPnet vLLM fork](https://github.com/espnet/vllm) provides conversion tools
and an OpenAI-compatible serving API. Follow its
[checkpoint conversion guide](https://github.com/espnet/vllm/blob/main/examples/espnet/MODELS.md)
and [reference clients](https://github.com/espnet/vllm/blob/main/examples/espnet/clients/README.md).
A native `.pt` file must be converted into a vLLM model directory first.

The fork currently documents **general-SFT audio generation as unsupported**
because its decoding path does not enforce the text-to-audio transition required
by that checkpoint. Use native ESPnet for this workflow. The fork documents
speech-generation support for the TTS-SFT checkpoint; see the
[Bagpiper-TTS serving instructions](../../bagpiper_tts/speechlm1/README.md#vllm-serving).

## Setup and inputs

Activate the [SpeechLM environment](../../../espnet2/speechlm/INSTALL.md)
before launching training. `run.sh` uses the active Python environment and
invokes `torchrun` directly. See the
[template's training-only layout](../../TEMPLATE/speechlm1/README.md#training-only-recipes)
for environment activation and scheduler integration.

Training starts from prepared inputs:

- **Dataset manifests:** SpeechLM JSON files containing `data_entry` and
  `samples`, with paths to the corresponding text, audio, or dialogue files.
- **Length statistics:** `stats_<task>_<name>.jsonl`, with one
  `{"example_id": length}` record per line for each task/dataset combination.

Convert Hub Parquet data into these manifests and reader inputs before training.
Consult the [dataset card](https://huggingface.co/datasets/espnet/Bagpiper_SFT_Data)
for its schema and current release status.

For a dialogue dataset, the manifest names its JSONL reader input and example IDs:

```json
{
  "data_entry": [
    {"name": "dialogue", "reader": "dialogue", "path": "/path/to/dialogues.jsonl"}
  ],
  "samples": ["example_001", "example_002"]
}
```

Each JSONL row contains `example_id` and `messages`, with messages represented as
`[role, modality, content]`. Training rows include the assistant's target text/audio;
inference rows can contain only the user request and any input audio.

Pass one `task:name:dataset.json[:factor]` per option, repeating the option
for additional specifiers. Supported
tasks are `text_to_audio`, `audio_to_text`, `text_only`, and `dialogue`; use
distinct training and validation names. Registered datasets instead use
`--train-registered-specifier` / `--valid-registered-specifier` with
`task:name[:factor]`. Set `ESPNET_DATASET_REGISTRY` to a YAML registry file
(or colon-separated registry files) whose entries map dataset names to manifest
paths, for example:

```yaml
train:
  path: /path/to/train.json
valid:
  path: /path/to/valid.json
```

Then `--train-registered-specifier "dialogue:train"` and
`--valid-registered-specifier "dialogue:valid"` select those manifests.
Each training/validation split requires at least one data option; registered
and unregistered datasets can be combined by supplying both options for a split.

Quote the whole argument once for the shell. Each argument is a literal
specifier; embedded apostrophes, quotation marks, and backslashes are preserved.
For example:

```bash
./run.sh --stage 3 --stop-stage 3 --ngpu 8 \
    --stats-dir /path/to/stats \
    --train-unregistered-specifier "dialogue:train:/path with spaces/train.json" \
    --train-unregistered-specifier "text_only:books:/data/reader's books/train.json" \
    --valid-unregistered-specifier "dialogue:valid:/path with spaces/valid.json"
```

Use the same literal form for inference, such as
`--test-unregistered-specifier "dialogue:test:/path with spaces/requests.json"`.
The training and statistics Python CLIs and both recipe launchers accept repeated
training/validation options, including the SFT aliases. Migrate an old
`--train-unregistered-specifier "A B"` to
`--train-unregistered-specifier "A" --train-unregistered-specifier "B"`, and remove
inner quotes previously added around paths. In shell files passed via `--config`,
use arrays such as `train_unregistered_specifier=("A" "B")`; a scalar represents
one specifier. Explicit CLI options replace that option's configured array.
Direct Python `DataIteratorFactory` callers may still pass legacy
whitespace-separated strings with their original `.split()` behavior, or lists
of literal specifiers for paths containing whitespace. Paths containing `:` remain
unsupported by the existing specifier format.

Registered inference uses `--test-registered-specifier "dialogue:test"` and
requires the corresponding registry entry. Inference accepts exactly one
registered or unregistered test specifier option.

The recipe uses BF16 and TorchTitan FSDP2. The default FlashAttention-3 backend
targets Hopper GPUs such as H100/H800. On other hardware, select a supported
backend for both `model.model_conf.attn_implementation` and
`multimodal_io.continuous_audio.attn_implementation`.

**Checkpoint compatibility:** preserve the original `multimodal_io` mapping
order, tokenizer, codec, and architecture when using existing weights. Vocabulary
IDs depend on that order. When saving a modified configuration with PyYAML, use
`yaml.safe_dump(config, sort_keys=False)`.

## Training

For post-training audio QA, see the [WEST-aligned four-GPU GRPO profile](WEST_GRPO.md) (32 × eight candidates, 1,000 updates, a checkpoint every 100 updates for the ordinary evaluator).

### Curriculum and recipe defaults

| Stage | Configuration | Initialization | Steps | Peak LR | LR warmup | Accumulation | Min. LR ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Warmup** | [conf/train.yaml](conf/train.yaml) | Qwen3-8B-Base | 10,000 | 5e-4 | 100 | 4 | 1.0 |
| **Pretraining** | [conf/tuning/train_pretrain.yaml](conf/tuning/train_pretrain.yaml) | Warmup checkpoint | 600,000 | 1e-4 | 5,000 | 4 | 0.3 |
| **SFT** | [conf/tuning/train_sft.yaml](conf/tuning/train_sft.yaml) | Pretrained checkpoint | 50,000 | 1e-5 | 1,000 | 1 | 0.1 |

The audio encoder and codec remain frozen throughout. Warmup also freezes the
decoder layers while training the multimodal interface; pretraining and SFT
train the decoder. Warmup keeps a constant LR after its initial ramp; the later
stages use cosine decay.

These are **TorchTitan starting configurations**, separate from the paper's
original training schedule and 600B-token budget. Each stage packs up to 8,192
tokens per GPU per micro-batch. Adjust the token budget, accumulation, number of
steps, and LR schedule for your data and hardware. `dp_shard: -1` uses the GPU
count selected by the launcher.

### Launch the stages

Run from `egs2/bagpiper/speechlm1`, replacing the paths with prepared manifests
and statistics. `./run.sh` runs five stages in order: warmup, pretraining,
SFT, export, and inference. Use `--stage` / `--stop-stage` to select a range.
For warmup alone:

```bash
./run.sh --stage 1 --stop-stage 1 --ngpu 8 \
    --stats-dir /path/to/pretrain_stats \
    --train-unregistered-specifier "text_to_audio:train:/path/to/train.json" \
    --train-unregistered-specifier "audio_to_text:train:/path/to/train.json" \
    --train-unregistered-specifier "text_only:text_train:/path/to/text_train.json" \
    --valid-unregistered-specifier "text_to_audio:valid:/path/to/valid.json" \
    --valid-unregistered-specifier "audio_to_text:valid:/path/to/valid.json" \
    --valid-unregistered-specifier "text_only:text_valid:/path/to/text_valid.json"
```

For pretraining, repeat the data arguments with `--stage 2 --stop-stage 2`.
Each stage's configuration, output directory, and starting weights are written
in `run.sh`. Pretraining initializes from the latest complete checkpoint of
`exp/warmup` and continues `exp/pretrain` once that has a checkpoint of its own.
Restart an interrupted run with the same command. The paper balances caption-to-audio,
audio-to-caption, and text-only training through their token budgets; configure
your data mixture and sampling factors accordingly.

For SFT, use prepared instruction dialogues with rich captions and the
task-appropriate text/audio turns:

```bash
./run.sh --stage 3 --stop-stage 3 --ngpu 8 \
    --stats-dir /path/to/sft_stats \
    --train-unregistered-specifier "dialogue:sft_train:/path/to/sft_train.json" \
    --valid-unregistered-specifier "dialogue:sft_valid:/path/to/sft_valid.json"
```

You can also initialize SFT directly from the released Bagpiper-Base `base.pt`
with a matching model configuration, by passing it as `--resume-path`.
`--train-config` and `--output-dir` can override the selected training stage;
select only one training stage when using these overrides.

To run several training stages together, supply separate SFT inputs with
`--sft-stats-dir`, `--sft-train-unregistered-specifier`, and
`--sft-valid-unregistered-specifier`, or their registered counterparts
`--sft-train-registered-specifier` and `--sft-valid-registered-specifier`.
The older `--sft-train-specifier` and `--sft-valid-specifier` names remain
aliases for unregistered inputs. SFT can combine both data routes.
When starting at stage 3, each split uses its SFT-specific options if supplied;
otherwise it falls back to that split's ordinary training/validation options.
Running through stage 5 also needs `--inference-config` and
either `--test-unregistered-specifier` or `--test-registered-specifier`.
An explicit `--resume-path` initializes only
the first selected training stage; subsequent stages use its checkpoints.

### Initialize, resume, and export

| Operation | How to run it |
| --- | --- |
| Run the next stage | `--stage 2 --stop-stage 2` or `--stage 3 --stop-stage 3`. The recipe starts it from the latest complete checkpoint of the stage before it, with a fresh optimizer, scheduler and step counter. |
| Continue an interrupted stage | The same command again. Once a stage's own output directory has a checkpoint, the recipe continues from it rather than starting over, and the optimizer, scheduler and step come back with it. |
| Start from other weights | `--resume-path` with a complete native `.pt` file or DCP directory. It wins over the stage chaining. |
| Decode without training | `--stage 5` with `--export-path` and `--train-config` pointing at a downloaded model directory. |
| Prepare weights for inference | Export the model from DCP into a single `.pt` file with the command below. |

Native weight initialization requires an exactly matching model configuration
and `pp_degree: 1`; multi-GPU FSDP initialization is supported. Model construction
loads the pretrained components before replacing their weights with the selected
checkpoint. Keep gradient accumulation unchanged across resume, since data
progress is measured in micro-batches; the launcher saves batch assignments by default.

Export on CPU with enough RAM for the full model. The recipe takes the
latest complete checkpoint:

```bash
./run.sh --stage 4 --stop-stage 4
```

Name another one with `--checkpoint-dir`. Export refuses to overwrite an
existing file; use a new `--export-path` when exporting updated weights, or
run stage 5 to decode the existing export. Inference uses the saved training
configuration when available, unless `--train-config` is supplied.
You can also call the module directly:

```bash
python -m espnet2.speechlm.bin.export_checkpoint \
    --checkpoint-dir exp/sft/checkpoints/step_50000 \
    --output exp/sft/model.pt --dtype bfloat16
```

For multiple nodes, launch on each node with `--num-nodes N --node-rank R
--master-addr HOST --master-port PORT` and shared data/output paths. `--ngpu`
counts GPUs per node. Relative paths resolve from the recipe directory;
`./run.sh --help` lists the options, and W&B is disabled by default.
Export and inference run only on node rank 0, avoiding duplicate writes to
shared output paths.

## Citation

```bibtex
@inproceedings{tian2026bagpiper,
  title     = {Bagpiper: Solving Open-Ended Audio Tasks via Rich Captions},
  author    = {Jinchuan Tian and Haoran Wang and Bo-Hao Su and Chien-yu Huang and
               Qingzheng Wang and Jiatong Shi and William Chen and Xun Gong and
               Siddhant Arora and Chin-Jou Li and Masao Someki and Takashi Maekaku and
               Keita Goto and Yusuke Shinohara and Jin Sakuma and
               Chao-Han Huck Yang and Shinji Watanabe},
  booktitle = {Third Conference on Language Modeling},
  year      = {2026},
  url       = {https://openreview.net/forum?id=FuHs64E3X6}
}
```

## Optional Miles RL stage

Optional stage 6 adds native RL through the unchanged Miles library and a
persistent SGLang Bagpiper engine. The main templates are `conf/rl.yaml`
(one H100, collocated) and `conf/rl_disagg_async.yaml` (two H100s, one learner
and one rollout). Both retain 32 prompts × 8 candidates, five default updates
and the `bagpiper_qa_v1` reward (accuracy and format, equal weights).
Small-GPU memory, probability and full-loop acceptance remain required.

Use the shared [prepare/train/evaluate guide](../../../espnet2/rl/README.md) and
[environment setup](../../../espnet2/rl/ENVIRONMENT.md). Public AVQA preparation
uses `python -m espnet2.rl.tasks avqa`; user audio additionally requires questions,
choices and reference answers. Keep independent train/dev manifests and the
original native checkpoint configuration, tokenizer, codec/audio assets and
activation checkpointing. Reference answers supervise reward without entering
the model prompt or selecting the extracted prediction.

```bash
python -m espnet2.bin.rl_train --config conf/rl.yaml \
  --manifest /path/to/train.jsonl --eval-manifest /path/to/dev.jsonl \
  --checkpoint /path/to/native.pt --train-config /path/to/native.yaml \
  --output-dir /path/to/fresh/run --validate-only
```

Remove `--validate-only` to train. Existing `run.sh --stage 6` and `rl.sh`
preparation/stage options forward training to the same entry. Two-GPU execution
also takes explicit Ray/node selectors as described in the shared guide.

Optional think templates and the four-H100 synchronous WEST example live under
`conf/advanced/`. The [WEST guide](WEST_GRPO.md) distinguishes its raw-T1 loss,
top-k sampling and native final-answer reward from the main templates. Changing
prompt, reward or parser is an explicit experiment change. Current public
examples do not require private admission/observer or periodic-evaluation tools.

Evaluate a complete matched held-out set with
`espnet2.speechlm.model.speechlm.rl.bagpiper.evaluate`. Historical fuzzy QA
accuracy, exact final-choice accuracy and format bonus are distinct; preserve
raw answers and report the selected metric and denominator. Training reward or
nonzero gradients alone do not demonstrate MMAU improvement.

### QA templates and measured update times

The Bagpiper QA templates use FP32 native SDPA and SGLang Triton
attention with IEEE FP32 arithmetic, CPU Adam and GPU reference scoring with
CPU storage between passes. They use at most two candidates and 2,048 padded
tokens per microbatch, preserving the complete 32 × 8 update. One GPU uses
`miles_shm`; two GPUs use Miles NCCL.

Observed means across the four non-warmup update intervals were:

| Measured time (s/update) | One H100, synchronous | Two H100s, asynchronous |
| --- | ---: | ---: |
| Native learner | 377.540 | 426.046 |
| Outside native | 413.158 | 70.406 |
| Update cadence | 790.699 | 496.452 |

These intervals exclude startup and final checkpoint/publication/cleanup.
Table cells are rounded independently. Outside-native time already includes
its rollout/publication waits. Layouts differ in overlap and behavior auditing;
these measurements do not isolate a transport speedup or demonstrate linear
GPU scaling.

Bagpiper QA passed five-update engineering acceptance on one and two H100s,
including strict probability/support checks, weight-publication acknowledgments,
clean exit and CPU checkpoint audits. Matched bounded greedy evaluations
completed 32 items each for SFT and both final native checkpoints. The two-GPU
final had one token-limit truncation, retained in the full 32-item denominator.
These short checks do not establish long-run stability, a quality gain or full
MMAU results.

### Worked example: one GPU

Use the reviewed environment from the
[RL environment guide](../../../espnet2/rl/ENVIRONMENT.md), with
`ESPNET_RL_SOURCE`, `ESPNET_RL_ENV`, `ESPNET_MILES_SOURCE` and
`ESPNET_SGLANG_SOURCE` set to its actual paths. Supply a matching native Bagpiper
SFT checkpoint and released SpeechLM YAML, plus a local raw train parquet from
an identified AVQA revision. A native checkpoint is a single model-state file
(raw state or weights under `module`); export a supervised DCP first using
`espnet2.speechlm.bin.export_checkpoint`. Model weights and AVQA are not supplied
by the RL installer. Use fresh output paths throughout this example.

```bash
. "$ESPNET_RL_ENV/bin/activate"
export PYTHONPATH="$ESPNET_MILES_SOURCE"
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset PYTORCH_CUDA_ALLOC_CONF
cd "$ESPNET_RL_SOURCE"
export QA_WORK=/absolute/path/to/new-bagpiper-qa-pilot
export QA_CHECKPOINT=/absolute/path/to/bagpiper-sft/bagpiper.native.pth
export QA_NATIVE_YAML=/absolute/path/to/matching/released-train.yaml
export QA_PARQUET=/absolute/path/to/avqa/train.parquet
export QA_DATASET_REVISION=ACTUAL_DATASET_COMMIT
```

Build checkpoint-compatible tokenizer/codec/audio metadata on CPU. This command
fetches only pinned public metadata, not model weights. Its optional
`--text-assets`, `--audio-assets`, `--codec-assets` use existing local metadata.
The released YAML's modality order, freezing and activation-checkpointing
settings are retained; metadata preparation does not establish model/GPU fit.

```bash
python -m espnet2.speechlm.model.speechlm.rl.bagpiper.prepare_assets \
  --train-config "$QA_NATIVE_YAML" --output-dir "$QA_WORK/assets"
python -m espnet2.rl.tasks avqa --input "$QA_PARQUET" \
  --source-dataset gijs/avqa-processed --source-revision "$QA_DATASET_REVISION" \
  --source-split train --qa-template default --train-count 3200 \
  --heldout-count 32 --seed 42 --output-dir "$QA_WORK/data"
```

The preparer needs enough eligible distinct audio/IDs for both partitions.
It creates `data/train.jsonl`, `data/dev.jsonl`, audio and `admission.json` under
`QA_WORK`. The default prompt matches the main template's `bagpiper_qa_v1` reward;
native-answer/WEST-training profiles have different explicit prompt/reward
contracts. The learner's allocator setting above stays out of the memory-saver
inference subprocess; the one-GPU profile needs the separate shared-memory
budget described in [resource planning](../../../espnet2/rl/ENVIRONMENT.md#resource-planning).

Create a personal YAML outside the source checkout. Merge the asset receipt's
paths into the template's existing adapter options, retaining its memory
settings. The five-step pilot writes its full milestone only at step 5.

```bash
python - <<'PY'
import json, os, sys
from pathlib import Path
import yaml

work = Path(os.environ["QA_WORK"]).resolve()
source = Path(os.environ["ESPNET_RL_SOURCE"]).resolve(strict=True)
receipt = json.loads((work / "assets/asset_manifest.json").read_text())
cfg = yaml.safe_load(
    (source / "egs2/bagpiper/speechlm1/conf/rl.yaml").read_text()
)
cfg["adapter_options"].update(receipt["adapter_options"])
cfg.update(
    train_config=receipt["train_config"],
    checkpoint=str(Path(os.environ["QA_CHECKPOINT"]).resolve(strict=True)),
    manifest=str(work / "data/train.jsonl"),
    eval_manifest=str(work / "data/dev.jsonl"),
    output_dir=str(work / "run"), steps=5, save_interval=5,
    miles_source=str(Path(os.environ["ESPNET_MILES_SOURCE"]).resolve(strict=True)),
    sglang_source=str(Path(os.environ["ESPNET_SGLANG_SOURCE"]).resolve(strict=True)),
    rollout_python=sys.executable,
)
with (work / "pilot.yaml").open("x") as stream:
    yaml.safe_dump(cfg, stream, sort_keys=False)
PY
python -m espnet2.bin.rl_train --config "$QA_WORK/pilot.yaml" \
  --data-admission "$QA_WORK/data/admission.json" --validate-only
```

Validation checks configuration, sources and admission; it does not load the
checkpoint or validate GPU memory/numerics. Run the following only on an
available authorized H100 with adequate host RAM/disk. No Ray daemon is needed
for this one-GPU synchronous profile. Use a dedicated GPU 0, and wait for each
command to exit before starting the next. Evaluate the original weights first,
train from the same pilot YAML, then evaluate the saved native weights:

```bash
CUDA_VISIBLE_DEVICES=0 python -m espnet2.speechlm.model.speechlm.rl.bagpiper.evaluate \
  --config "$QA_WORK/pilot.yaml" --checkpoint "$QA_CHECKPOINT" --policy-step 0 \
  --manifest "$QA_WORK/data/dev.jsonl" --output "$QA_WORK/before" \
  --qa-protocol west --temperature 0 --samples 1 --max-new-tokens 2048 \
  --audio-seconds 30 --batch-size 32 --device cuda:0
CUDA_VISIBLE_DEVICES=0 python -m espnet2.bin.rl_train --config "$QA_WORK/pilot.yaml" \
  --data-admission "$QA_WORK/data/admission.json"
CUDA_VISIBLE_DEVICES=0 python -m espnet2.speechlm.model.speechlm.rl.bagpiper.evaluate \
  --config "$QA_WORK/run/frozen_config.json" \
  --checkpoint "$QA_WORK/run/step-000005.native.pth" --policy-step 5 \
  --manifest "$QA_WORK/data/dev.jsonl" --output "$QA_WORK/after" \
  --qa-protocol west --temperature 0 --samples 1 --max-new-tokens 2048 \
  --audio-seconds 30 --batch-size 32 --device cuda:0
```

Baseline evaluation uses `pilot.yaml` because the training run does not exist
yet. Never train from an evaluator's frozen config: evaluation sets one sample
per prompt. Greedy evaluation intentionally omits `--verify-native`; training's
sampled-action probability checks are separate. Final evaluation uses
`*.native.pth`, not the combined optimizer `*.pt` checkpoint.
The evaluator's 2,048 response tokens extend this training profile's engine
context from 2,048 to 2,560 and reduce concurrent requests from eight to six;
verify evaluation memory independently of training.

Each evaluation retains `responses.json`, `items.jsonl`, `protocol.json`,
`summary.json` and `completion.json`. Require success and the same ordered 32 dev
IDs/settings in both outputs. Compare **`summary.v1_accuracy`**, matching the
main recipe's answer extractor, and also report `west_accuracy`; this evaluator
still names `west_accuracy` its primary metric. Check `count == 32` and include
truncations/unresolved answers in the reported denominator.

Training retains `run/metrics.jsonl`, rollout evidence, `frozen_config.json`,
`step-000005.pt` (full state) and `step-000005.native.pth`. Five updates and 32
local-dev items are an engineering pilot, not full MMAU or quality-improvement
acceptance. File/PCM exclusions do not prove component/SFT independence. This
one-H100 profile has five-update GPU-loop evidence with the reviewed assets;
its CPU checkpoint audit and bounded greedy evaluation also passed. The
corresponding two-H100 profile passed the same engineering checks.

### Held-out QA evaluation on MMAU test-mini

AVQA is the QA training set; QA quality is scored on MMAU test-mini, 1,000
multiple-choice items over sound, music and speech
([`gamma-lab-umd/MMAU-test-mini`](https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini),
CC BY-NC 4.0). `local/prepare_mmau_test_mini.sh` downloads its parquet at a
pinned revision, checks the hash and writes the held-out manifest:

```bash
local/prepare_mmau_test_mini.sh --output-dir "$QA_WORK/mmau"
```

This creates `mmau/test_mini.jsonl`, its audit file and `mmau/audio/`. Pass
`--data-input /path/to/test_mini.parquet` to reuse a local copy of the same file.
Option letters are stripped from the choices and the answer, as the official MMAU
matcher expects, and each item keeps MMAU's task, category, sub-category and
difficulty so `summary.json` also reports accuracy `by_category`.

The default `--qa-template bagpiper` writes the native prompt of the WEST-aligned
profile, scored with `--qa-protocol bagpiper_native`. For the main templates
prepare with `--qa-template default` and score with `--qa-protocol west`; the
evaluator rejects a manifest whose template does not match the protocol. Set the
manifest as `eval_manifest` of the run, or pass it to the evaluator:

```bash
CUDA_VISIBLE_DEVICES=0 python -m espnet2.speechlm.model.speechlm.rl.bagpiper.evaluate \
  --config /path/to/run/frozen_config.json \
  --checkpoint /path/to/run/step-001000.native.pth --policy-step 1000 \
  --manifest "$QA_WORK/mmau/test_mini.jsonl" --output "$QA_WORK/mmau_step1000" \
  --qa-protocol bagpiper_native --temperature 0 --samples 1 \
  --max-new-tokens 2048 --audio-seconds 30 --device cuda:0
```

Decoding is greedy with up to 2,048 new tokens and every clip cut to its first
30 s. Check `count == 1000` in `summary.json`; truncated and unresolved answers
stay in the denominator.

### Two-speaker ASR from a captioner policy

`multispeaker_cpwer` is flat wherever the response is worse than silence, which
is where an audio captioner policy starts; the
[shared guide](../../../espnet2/rl/README.md) explains why that stops learning.
Measured on 256 mixtures at 0.3 overlap with one unchanged Bagpiper policy and
the preparer's default instruction, the reward took 1 distinct value over the
whole set. With the shaped reward
(`conf/advanced/rl_multispeaker_cpwer_shaped.yaml`) and `--prompt-template
verbatim_tagged`, the same policy and mixtures gave 29 distinct rewards, and 200
steps took cpWER mean 1.6177 to 0.0626, with 249 of 256 mixtures improved and
none worsened.

## RL results

Task experiments from a base Bagpiper checkpoint; configs are under `conf/advanced/`.
"Before" is the unchanged checkpoint with the same prompt on the same held-out items,
and tests are paired per item. The runs used the batch and GPU layout stated below,
not the one-GPU geometry of the shipped templates.

**Two-speaker ASR** (`rl_multispeaker_cpwer.yaml`, plain reward, and
`rl_multispeaker_cpwer_shaped.yaml`, both with `--prompt-template verbatim_tagged`):
one GPU, learner and engine collocated, 8 prompts × 8 candidates, 200 updates on
0.3-overlap mixtures. Mean cpWER on 256 held-out mixtures per overlap, greedy:

| Overlap | Before | After, plain reward | After, shaped reward |
| --- | ---: | ---: | ---: |
| 0.0 (not trained on) | 1.8618 | 0.0516 | 0.0533 |
| 0.3 (trained on) | 1.6177 | 0.0629 | 0.0626 |
| 0.7 (not trained on) | 1.3615 | 0.2947 | 0.2535 |

At 0.3 overlap 249 of 256 mixtures improved and 0 worsened under either reward (sign
test p=2.8e-15). The base policy answered with captions (tag-format rate 0.2656,
98.12 words per response credited to no speaker); after RL these are 1.0000 and 3.00.
The two rewards are indistinguishable, so the instruction, not the shaping, is what
made the task learnable. This does not show how much of the drop is speaker
separation. Changing the instruction alone, with no training, lowered cpWER by 1.1191
(p=5.1e-07) through shorter responses while the tag-format rate did not move (+0.016,
p=0.75). After RL the format rate is flat across overlaps (0.996 / 1.000 / 0.984)
while cpWER is not, so format alone does not explain the result, but update-0 output
was never rescored in the correct format, so the split is not quantified.

**Closed-set speaker identification, 10 choices** (`rl_speaker_id.yaml`): 4 GPUs (2
learners, 2 rollout engines), 300 updates, LibriSpeech dev-clean with 40 speakers
split by utterance (2139 train, 535 held-out), greedy, one sample:

| Metric on the 535 held-out utterances | Before | Update 50 | McNemar p |
| --- | ---: | ---: | ---: |
| Format rate | 0.0505 | 1.0000 | 2.4e-153 |
| Answer rate | 0.6150 | 1.0000 | 1.9e-62 |
| Accuracy over all items | 0.0617 | 0.0991 | 0.0066 |
| Accuracy over answered items (chance 0.1) | 0.1003 | 0.0991 | |

RL learned the format and to always answer; it learned no speaker recognition. The
accuracy rise is coverage only, and accuracy stayed between 0.0972 and 0.1215 from
update 50 to 300 (0.0972 at 300), never significantly above chance. At update 300
accuracy was 0.1738 on 535 utterances seen in training against 0.0972 on unseen
utterances of the same speakers (Fisher p=3.29e-04): training items were memorized,
not voices. A data note: the first preparer keyed each candidate list on the speaker,
so with this split the list determined the label (2674 records, 40 distinct lists).
This was caught before these runs; they use per-utterance lists, now the default.

**Speaker verification, same/different** (`rl_speaker_verification.yaml`): 4 GPUs (2
learners, 2 rollout engines), LibriSpeech pairs, 184 training speakers and 31
held-out speakers never trained on. Balanced accuracy on two disjoint 558-item
held-out sets, unparsed answers counted as wrong:

| Held-out set | Decoding | Before | Update 50 | Update 100 | Paired change at update 100 |
| --- | --- | ---: | ---: | ---: | --- |
| A | greedy | 0.4982 | 0.8047 | 0.8907 | +39.25 pp, 95% CI [+35.77, +42.73], McNemar p=8.95e-47 |
| A | T=0.7 | 0.5358 | 0.7634 | 0.8530 | +31.72 pp, 95% CI [+27.20, +36.31], p=9.15e-32 |
| B | greedy | 0.4785 | 0.8011 | 0.8907 | +41.22 pp, 95% CI [+37.59, +44.79], p=4.58e-46 |
| B | T=0.7 | 0.4731 | 0.7294 | 0.8369 | +36.38 pp, 95% CI [+31.73, +40.82], p=1.00e-39 |

Both error types improved (TPR / TNR 0.104 / 0.892 to 0.882 / 0.900 on set A,
greedy), so this is not a shifted threshold, and update 100 exceeds a model-free
baseline (MFCC cosine similarity with an oracle threshold, 0.8136 on A and 0.8082 on
B) that update 50 did not. It does not separate voice from recording channel: in
LibriSpeech one speaker largely means one recording setup. Training ran 150 updates;
the update-150 checkpoint was not evaluated on held-out data.

**Multiple-choice audio QA, trained on AVQA and scored on MMAU test-mini**
(WEST-aligned setting of `rl_west_4gpu.yaml`, 1000 updates). Accuracy on the 1,000
MMAU test-mini items, native prompt and answer protocol, greedy, prepared as in
[Held-out QA evaluation on MMAU test-mini](#held-out-qa-evaluation-on-mmau-test-mini):

| Update | 0 | 100 | 900 | 1000 |
| --- | ---: | ---: | ---: | ---: |
| MMAU test-mini accuracy | 73.9% | 72.4% | 76.2% | 75.0% |

The paired 95% interval of the change at update 1000 (+1.1 pp) is [-1.26, +3.46] pp
and includes zero; only update 900's (+2.3 pp, [+0.01, +4.59] pp) excludes it, with
no correction for the ten evaluations. This is consistent with a small gain but
does not establish one.
