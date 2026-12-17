---
title: Spoken dialogue
emoji: 🗣️
colorFrom: indigo
colorTo: blue
sdk: gradio
python_version: "3.12"
sdk_version: 6.27.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Talk to a VAD, ASR, LLM and TTS cascade, live
tags:
  - espnet
  - spoken-dialogue
  - voice-activity-detection
  - automatic-speech-recognition
  - text-to-speech
models:
  - espnet/frontia_vad_v2_3
  - espnet/owsm_ctc_v4_1B
  - pyf98/owsm_ctc_v3.1_1B
  - espnet/owsm_v4_base_102M
  - HuggingFaceTB/SmolLM3-3B
  - ibm-granite/granite-3.3-2b-instruct
  - HuggingFaceTB/SmolLM2-1.7B-Instruct
  - microsoft/Phi-4-mini-instruct
  - allenai/OLMo-2-0425-1B-Instruct
  - espnet/kan-bayashi_ljspeech_joint_finetune_conformer_fastspeech2_hifigan
  - espnet/kan-bayashi_vctk_full_band_multi_spk_vits
  - espnet/kan-bayashi_ljspeech_vits
  - espnet/kan-bayashi_ljspeech_tacotron2
---

# Spoken dialogue

The source of a Hugging Face Space for a cascaded spoken dialogue system,
kept in this repository like the other demos. It is the live counterpart of
the notebook
[`Demos/sds_latency_demo.ipynb`](https://github.com/espnet/notebook/blob/master/Demos/sds_latency_demo.ipynb)
and offers these model choices:

| stage | choices (default first) | class |
|---|---|---|
| VAD | frontia v2.3 online, frontia v2.3 offline (+0.99 s), WebRTC | `FrontiaVADModel`, `WebrtcVADModel` |
| ASR | OWSM-CTC v4 1B, OWSM-CTC v3.1 1B, OWSM v4 base 102M | `OWSMCTCModel`, `OWSMModel` |
| LLM | SmolLM2 1.7B, SmolLM3 3B, Granite 3.3 2B, Phi-4 mini 3.8B, OLMo 2 1B | `HuggingFaceLLM` |
| TTS | Conformer-FS2+HiFiGAN (LJSpeech), Full-band VITS (VCTK 44.1 kHz), VITS (LJSpeech), Tacotron 2 (LJSpeech) | `ESPnetTTSModel` |

## How a turn runs

The microphone streams to the VAD in chunks of 0.2 s. The VAD is a
`TurnDetector` per session and runs on the CPU: ZeroGPU attaches a GPU only
while a `@spaces.GPU` function runs, and the chunks arrive between those
calls. When the VAD finds the end of a turn, one GPU call (`respond`) runs ASR,
the LLM (streamed, at most 64 tokens) and TTS, and the reply plays back. If
synthesis fails, the text reply remains in the conversation history. The
microphone is ignored while it plays and for a second after (`ECHO_SECS`: the
reply starts playing in the browser a while after it is returned), so that the
system does not answer itself, and the VAD starts afresh after it. A turn whose
transcript has no word (ASR returns nothing, or only punctuation, for noise
or an echo) is shown but not answered, and so is a turn whose loudest sample
is below 0.03 (`QUIET_PEAK`, about -30 dBFS): room noise the VAD took for
speech, which ASR would make words of. A reply cut by the token limit ends at
its last full sentence.

The page plays back the turn exactly as the VAD sent it to ASR, and shows its
length and what ASR heard, so that a wrong reply can be traced to the VAD's
cut, the recognition, or the LLM.

Each turn shows the milliseconds of every stage: the VAD's wait after the end
of speech (`endpoint_delay_s`: hangover, median filter and, offline, the
look-ahead), ASR, the LLM's first text and whole reply, and TTS.

The LLM sees the system prompt and the last six turns. A turn is cut at 30 s
(`MAX_SECS`, including VAD padding): speech after the cut is ignored while the
reply plays, and the next turn starts after it. The Space serves one live
microphone session at a time (`concurrency_limit=1`, `time_limit=300`).

## Running and publishing

```sh
pip install -r requirements.txt gradio
python app.py   # http://127.0.0.1:7860
```

`ASR_MODEL_TAG`, `LLM_MODEL_TAG` and `TTS_MODEL_TAG` replace the default of
their stage. `DEVICE` decides where ASR, the LLM and TTS run and takes
precedence over everything else; with it unset the choice is CUDA on ZeroGPU
(`SPACES_ZERO_GPU`) or when torch reports a GPU, and CPU otherwise. The
defaults are loaded when the app starts; the other choices when first picked.

The Space runs on ZeroGPU. To publish, from the ESPnet checkout:

```sh
hf auth login
hf upload espnet/spoken-dialogue egs2/TEMPLATE/sds1/demo . --repo-type space
```

then set the Space's hardware to ZeroGPU in its settings.
