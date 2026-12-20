# ESPnet3 recipe templates

These directories provide defaults for recipes that use the corresponding system in `espnet3/systems/`. They are not standalone recipes: each corpus recipe supplies its own `run.py`, dataset implementation, and configuration overrides.

| Template | Purpose | Example recipe |
| --- | --- | --- |
| [esp2_asr](esp2_asr/README.md) | ESPnet2-based automatic speech recognition | [LibriSpeech 100h](../librispeech_100/esp2_asr) |
| [esp2_cls](esp2_cls/README.md) | ESPnet2-based audio classification | [MELD](../meld/esp2_cls) |
| [esp2_codec](esp2_codec/README.md) | ESPnet2-based neural audio codec | [LibriTTS](../libritts/esp2_codec) |
| [esp2_enh](esp2_enh/README.md) | ESPnet2-based speech enhancement/separation | [VCTK-Noisy](../vctk_noisy/esp2_enh) |
| [esp2_lid](esp2_lid/README.md) | ESPnet2-based language identification | [VoxLingua107](../voxlingua107/esp2_lid) |
| [esp2_s2t](esp2_s2t/README.md) | ESPnet2-based speech-to-text with a Whisper vocabulary, including serialized output training | [AMI](../ami/esp2_s2t) |
| [esp2_st](esp2_st/README.md) | ESPnet2-based speech translation | [MuST-C](../must_c/esp2_st) |
| [knnvc](knnvc/README.md) | Voice conversion with kNN-VC (frozen WavLM features, kNN regression, trained HiFi-GAN vocoder) | [LibriSpeech 100h](../librispeech_100/knnvc) |
| [f5tts](f5tts/README.md) | Native ESPnet3 F5-TTS | [LibriTTS](../libritts/f5tts) |
| [lace](lace/README.md) | Fine-tune a codec with LACE's layer-adaptive quantizer | [LibriTTS](../libritts/lace) |
| [speechlm](speechlm/README.md) | Native ESPnet3 multimodal SpeechLM (TorchTitan / DeepSpeed) | [Bagpiper](../bagpiper/speechlm) |

Use the system README to understand the expected data, provided stages and metrics, and the typical recipe workflow. Corpus-specific choices belong in that recipe's `conf/` and `dataset/` directories.
