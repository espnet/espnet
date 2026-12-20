# ESPnet3 knnvc template

## Overview

This template uses `espnet3.systems.knnvc.system.KNNVCSystem` for kNN-VC voice conversion (Baas, van Niekerk and Kamper, Interspeech 2023, <https://github.com/bshall/knn-vc>). A frozen WavLM-Large encoder turns speech into features, a parameter-free kNN converter replaces each source frame with the mean of its nearest target-speaker frames, and a HiFi-GAN vocoder trained on (prematched) WavLM features turns the result back into a waveform. Only the vocoder is trained. Corpus recipes supply the dataset implementation and configuration overrides; this directory provides shared defaults. The method is integrated in `egs3/librispeech_100/knnvc`, whose README carries the acknowledgement, license notes, and citation.

## Data

A recipe's dataset class (`dataset/dataset.py`, a `BaseDataset` subclass) offers three views, each declaring its fields as a class attribute:

| View | Fields | Used by |
| --- | --- | --- |
| `audio` | `speech` (`audio`) | `prepare_features` |
| `vocoder` | `feats` (`feature`), `speech` (`audio`) | `train` |
| `conversion` | `speech` (`audio`), `reference_speech` (`reference_audio`), `target_reference` (`audio`), `target_speaker` (`text`), `pair_id` (`text`), `text` (`text`) | `infer`, `measure` |

`reference_audio` (a non-empty list of audio signals) and `feature` (a finite real-valued `(frames, dim)` matrix) are knnvc contract kinds, registered by `espnet3/systems/knnvc/src/contracts.py` (the recipe datasets and the inference runner import it, so a published bundle needs no `trust_user_code` for them). The `prepare_features` stage encodes every utterance of the `audio` view once and writes the features that the `vocoder` view reads back. Dataset download and preparation are recipe-specific.

## System Features

`KNNVCSystem` provides dataset creation, feature preparation, training, inference, measurement, and model packaging stages. `prepare_features` runs in parallel according to `parallel:` in the training config and can be resumed. It records the encoder, `prematch`, `topk`, and dataset settings beside the shards and refuses to resume with different settings, so stale features are never reused. There are no `collect_stats`, tokenizer, or demo stages: the demo UI has no asset type for a set of reference utterances yet.

## Inference contract

`conf/inference.yaml` declares the contract that every recipe, the published bundle, and a demo share. The inputs are `speech` (16 kHz mono `audio`), `reference_speech` (`reference_audio`) and `target_speaker` (`text`, optional: a cache key for the encoded references, needed only to avoid re-encoding them on every call). The output is `wav` (16 kHz mono `audio`), keyed by the conversion's `pair_id`. Conversions run one pair per call, so `batch_size` is left unset. A published bundle loads with `InferenceModel.from_pretrained` or `InferenceModel.from_packed`.

## Metrics

`conf/metrics.yaml` scores the converted audio with one `VersaMetric`. `whisper_wer` and `whisper_cer` transcribe it with OpenAI Whisper `base` (the ASR of the kNN-VC authors; needs `openai-whisper`) and score the transcript against the source utterance's `text`; scores only compare across systems scored by the same ASR. `utmos` is the UTMOS predicted MOS: it is reference-free and says nothing about whether the voice moved to the target speaker. `spk_similarity` is the cosine similarity between the speaker embeddings (ESPnet-SPK RawNet3) of the converted audio and of the conversion item's `target_reference`, the first utterance of the target speaker's reference set. WER and UTMOS are best for an unconverted output, so read them next to `spk_similarity`, and `spk_similarity` against the unconverted source (the recipe's `metrics_source_baseline.yaml`). A second metric, `SpeakerEER` (`espnet3/systems/knnvc/metrics/speaker_eer.py`), reports the kNN-VC paper's speaker-similarity EER: each converted utterance is scored against an enrollment utterance of its target speaker (label 0), the speaker's other held-out utterance `target_probe` against the same enrollment (label 1), and the EER over both is higher the harder it is to tell converted from genuine speech (up to 50%). VERSA has no such metric. VERSA is not on PyPI; install it with `tools/installers/install_versa.sh` and `openai-whisper` with pip.

```yaml
metrics:
  - metric:
      _target_: espnet3.components.metrics.versa.VersaMetric
      score_config:
        - name: whisper_wer
          model_tag: base
        - name: speaker
        - name: pseudo_mos
          predictor_types: [utmos]
      outputs: [whisper_wer, whisper_cer, utmos, spk_similarity]
      wav_key: wav
      ref_key: ref
      text_key: text
    inputs:
      wav: wav
      ref: dataset:target_reference   # an utterance of the target speaker
      text: dataset:text
```

## Commands

Run from a corpus recipe directory after configuring its dataset. Replace `<training_config>` with the recipe-specific path. The recipe's `run.py` uses `launch()` to combine these defaults with recipe-specific settings. When `--training_config` is also passed to `infer` or `measure`, `launch()` propagates only `exp_tag` and `exp_dir`, so anything else an inference config interpolates, such as `wavlm_checkpoint`, must be defined in that config too.

```bash
python run.py --stages create_dataset prepare_features \
  --training_config <training_config>
python run.py --stages train \
  --training_config <training_config>
python run.py --stages infer \
  --training_config <training_config> \
  --inference_config conf/inference.yaml
python run.py --stages measure \
  --training_config <training_config> \
  --inference_config conf/inference.yaml \
  --metrics_config conf/metrics.yaml
python run.py --stages pack_model upload_model \
  --training_config <training_config> \
  --inference_config conf/inference.yaml \
  --publication_config conf/publication.yaml
```
