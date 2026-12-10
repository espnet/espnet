# OpusLM native RL

Optional SpeechLM stage 10 uses the unchanged Miles library and persistent
SGLang inference. Native model/scoring/export/preparation live in
`espnet2/speechlm/rl`; model support remains in ESPnet. Use the shared
[RL guide](../../../espnet2/rl/README.md) and
[environment setup](../../../espnet2/rl/ENVIRONMENT.md).

| Architecture | Main configuration | GPUs |
| --- | --- | --- |
| Dialogue | `conf/rl_opuslm_dialogue_librispeech_1gpu.yaml` | One, collocated |
| Dialogue | `conf/rl_opuslm_dialogue_librispeech_2gpu_async.yaml` | Two, learner/rollout |
| Plain | `conf/rl_opuslm_librispeech_2gpu_async.yaml` | Two, learner/rollout |

Profiles retain 32 prompts × 8 candidates and five updates. Plain has no
accepted one-GPU profile. These templates
are not a claim that every layout has completed GPU or quality acceptance.

Prepare independent LibriSpeech train/dev splits with its ordinary data recipe,
then encode waveform conditions using the matching released DAC/XEUS/kmeans
assets. Select `opuslm_dialogue` for Dialogue:

```bash
python -m espnet2.speechlm.rl.prepare --family opuslm \
  --wav-scp /path/to/train/wav.scp --text /path/to/train/text \
  --model-assets /path/to/hf_assets --dac-config /path/to/dac.yaml \
  --dac-checkpoint /path/to/dac.pth --xeus-config /path/to/xeus.yaml \
  --xeus-checkpoint /path/to/xeus.pth --kmeans /path/to/km.mdl \
  --device cpu --output data/rl/train.jsonl
```

Record the preparation device: CPU/GPU codec quantization can differ. Retain
native nine-stream conditions, ARDelay padding, released decoder geometry and
asset hashes. Stage 10 covers waveform-to-text WER.
`conf/rl_opuslm_dialogue_multistream_tts_1gpu.yaml` samples nine-stream codec
actions with the shape-only `codec_block` reward; a reward on how the audio
sounds needs a codec decoder and a frozen ASR and is not provided.

Resolve assets/source paths in the selected YAML, then call
`python -m espnet2.bin.rl_train --config CONFIG` with the train/dev manifests,
native checkpoint/config and fresh output directory. Two-GPU async adds Ray
node selectors. Existing `run_rl_opuslm.sh`/stage 10 options forward to that entry.
Templates keep native FP32 and CPU Adam; preserve each profile's reference
placement and memory settings.

Evaluate every held-out prompt/group independently:

```bash
python -m espnet2.speechlm.rl.evaluate --config /path/to/run/frozen_config.json \
  --checkpoint /path/to/run/step-000005.native.pth --policy-step 5 \
  --manifest /path/to/dev.jsonl --output-dir /path/to/fresh/evaluation \
  --device cpu --rollout-gpus 1
```

Use the same effective paths/assets as training. The evaluator retains raw
responses, native probability checks, completion-mean WER, corpus WER and
failure counts. References supervise WER and remain outside the audio condition.
Historical small-run results are retained in the experiment archive, not used
as evidence of quality improvement or every small-GPU layout.

## RL results

No OpusLM RL run has a held-out before/after quality comparison. What exists are
two-update engineering checks of OpusLM Dialogue on one GPU, learner and engine
collocated, each at a reduced batch of the listed template. They test that learner
and rollout engine assign the same log-probability to the sampled actions; training
aborts when the maximum error exceeds the 0.03 gate.

| Config | Updates, batch | Log-prob max error (update 1, 2) | Other reading (update 1, 2) |
| --- | --- | --- | --- |
| `conf/rl_opuslm_dialogue_multistream_tts_1gpu.yaml` | 2, 2 prompts × 2 candidates | 3.002e-03, 2.911e-03 | `reward/invalid_codec` 0, 0 |
| `conf/rl_opuslm_dialogue_speaker_id_1gpu.yaml` | 2, 4 prompts × 4 candidates | 3.91e-05, 7.82e-05 | `reward/acc` 0.0, 0.0 |
| `conf/rl_opuslm_dialogue_mixed_1gpu.yaml` | 2, 4 prompts × 4 candidates | 8.06e-05, 3.39e-05 | `actor/grad_norm` 4.1834, 2.9376 |

What these show: sampled nine-stream codec actions are scored consistently by the
learner with about 10x margin, no stream sampled outside its own vocabulary slice,
and the sampled frames decode to a waveform. Appending a text instruction to a
prepared nine-stream prompt keeps the agreement. In a batch that mixes ASR with
speaker identification, the task with reward spread still drives a policy gradient
(grad norm 4.1834, against 2.09e-06 when speaker identification ran alone).

What these do not show: any quality change. Speaker-identification accuracy was 0 in
both updates, on data with two speakers. The multistream run uses the shape-only
`codec_block` reward on a text-dialogue checkpoint that never ended its own
generation in a 400-frame reference run; audio quality was not assessed and no TTS
training was run. Each update of the mixed run drew different prompts, so a reward
change between its two updates is not a before/after comparison.

A three-update text run and a two-update nine-stream run of the current code matched
the revision before the refactor: the nine-stream run bit for bit, the text run to a
final-weight difference of 4.3e-06 (rerunning the same code gives 3.6e-06).
