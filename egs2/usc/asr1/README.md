# USC: Uzbek Speech Corpus (ASR)

Recipe for the ISSAI Uzbek Speech Corpus (USC): about 105 hours of read Uzbek speech from
958 speakers, with manually checked transcripts, split into train / dev / test.

- Paper: M. Musaev et al., "USC: An Open-Source Uzbek Speech Corpus and Initial Speech
  Recognition Experiments", SPECOM 2021 ([arXiv:2107.14419](https://arxiv.org/abs/2107.14419))
- Original ESPnet1 recipe by the corpus authors: https://github.com/IS2AI/Uzbek_ASR
- Download: https://huggingface.co/datasets/issai/uzbek_speech_corpus (`ISSAI_USC.tar.gz`, 9.5 GB).
  `local/download_data.sh` fetches it automatically when `USC=downloads` in `db.sh`.
- License: the corpus is released by ISSAI and TUIT under CC BY 4.0 (the Hugging Face card
  lists MIT). Attribution: "ISSAI and TUIT Uzbek Speech Corpus".

Transcripts are lowercase Latin-script Uzbek without punctuation, with a plain ASCII
apostrophe for both oʻ / gʻ and the tutuq belgisi, so they are used as is. Each utterance
is treated as its own speaker, as in the original recipe.

The model configuration follows `egs2/ksc/asr1` (Transformer, CTC weight 0.3, BPE). Results
will be added in `RESULTS.md` once training is complete.

Usage:

```
./run.sh
```
