# google/WaxalNLP

- record: https://huggingface.co/datasets/google/WaxalNLP (huggingface), checked 2026-12-08
- creators: google; date 2026-09-01T16:15:42.000Z; access: open
- keys: ; 8 file(s)
- flags: CONFLICT between licence statements; restrictive class: SA; 65 upstream mention(s) to trace

## Licence statements

- [SA] dataset card metadata: ['cc-by-sa-4.0', 'cc-by-4.0']
- [unknown] file README.md: license:
- [SA] file README.md: cc-by-sa-4.0
- [permissive] file README.md: cc-by-4.0
- [unknown] file README.md: Provider            | Languages                                | License
- [SA] file README.md: Makerere University | Acholi, Luganda, Masaaba, Nyankole, Soga                                  | `CC-BY-SA-4.0`
- [permissive] file README.md: University of Ghana | Akan, Ewe, Dagbani, Dagaare, Ikposo                                       | `CC-BY-4.0`
- [SA] file README.md: Digital Umuganda    | Fula, Lingala, Shona, Malagasy, Amharic, Oromo, Sidama, Tigrinya, Wolaytta | `CC-BY-SA-4.0`
- [unknown] file README.md: Provider            | Languages                            | License
- [SA] file README.md: Makerere University | Acholi, Luganda, Kiswahili, Nyankole                            | `CC-BY-SA-4.0`
- [permissive] file README.md: University of Ghana | Akan (Fante, Twi), Baoule, Ewe                                  | `CC-BY-4.0`
- [SA] file README.md: Media Trust         | Fula, Igbo, Hausa, Yoruba, Nigerian Pidgin                      | `CC-BY-SA-4.0`
- [SA] file README.md: Loud and Clear      | Kikuyu, Luganda, Luo, Swahili                                   | `CC-BY-SA-4.0`
- [SA] file README.md: AIMS Senegal        | Bambara, Pular, Wolof                                           | `CC-BY-SA-4.0`
- [unknown] file README.md: Provider            | Dataset                                                  | License
- [permissive] file README.md: University of Ghana | [UGSpeechData](https://doi.org/10.57760/sciencedb.22298) | `CC BY 4.0`
- [SA] file README.md: Digital Umuganda    | [AfriVoice](DigitalUmuganda/AfriVoice)                   | `CC-BY-SA 4.0`
- [SA] file README.md: Makerere University | [Yogera Dataset](https://doi.org/10.7910/DVN/BEROE0)     | `CC-BY-SA 4.0`
- [SA] file README.md: Media Trust         |                                                          | `CC-BY-SA 4.0`
- [SA] file README.md: Loud and Clear      |                                                          | `CC-BY-SA 4.0`
- [SA] file README.md: AIMS Senegal        |                                                          | `CC-BY-SA 4.0`
- [unknown] file README.md: Please check the license for the specific languages you are using, as they may

## Upstream mentions (trace each one)

- path: data/TTS/ach/ach-train
- path: data/TTS/ach/ach-validation
- path: data/TTS/ach/ach-test
- path: data/TTS/bam/bam-train
- path: data/TTS/bam/bam-validation
- path: data/TTS/bam/bam-test
- path: data/TTS/bau/bau-train
- path: data/TTS/bau/bau-validation
- path: data/TTS/bau/bau-test
- path: data/TTS/ewe/ewe-train
- path: data/TTS/ewe/ewe-validation
- path: data/TTS/ewe/ewe-test
- path: data/TTS/fat/fat-train
- path: data/TTS/fat/fat-validation
- path: data/TTS/fat/fat-test
- path: data/TTS/fuf/fuf-train
- path: data/TTS/fuf/fuf-validation
- path: data/TTS/fuf/fuf-test
- path: data/TTS/ful/ful-train
- path: data/TTS/ful/ful-validation
- path: data/TTS/ful/ful-test
- path: data/TTS/hau/hau-train
- path: data/TTS/hau/hau-validation
- path: data/TTS/hau/hau-test
- path: data/TTS/ibo/ibo-train
- path: data/TTS/ibo/ibo-validation
- path: data/TTS/ibo/ibo-test
- path: data/TTS/kik/kik-train
- path: data/TTS/kik/kik-validation
- path: data/TTS/kik/kik-test
- path: data/TTS/lug/lug-train
- path: data/TTS/lug/lug-validation
- path: data/TTS/lug/lug-test
- path: data/TTS/luo/luo-train
- path: data/TTS/luo/luo-validation
- path: data/TTS/luo/luo-test
- path: data/TTS/nyn/nyn-train
- path: data/TTS/nyn/nyn-validation
- path: data/TTS/nyn/nyn-test
- path: data/TTS/pcm/train
- ... 25 more in the .json

## Content mentions

- UGSpeechData
- DigitalUmuganda/AfriVoice
- automatic-speech-recognition
- text-to-speech
- crowdsourced
- name: speaker_id
- The WAXAL dataset is a large-scale multilingual speech corpus for African languages, introduced in the paper [WAXAL: A Large-Scale Multilingual African Language Speech Corpus](https://huggingface.co/papers/2602.02734).
- [ASR v2 splits](https://huggingface.co/datasets/google/WaxalNLP/blob/5f4d8ca24f2b9d168b2ee545f1febaaff4b40580/README.md#asr-v2-splits-speaker-disjoint)
- The Waxal project provides datasets for both Automated Speech Recognition (ASR)
- and Text-to-Speech (TTS) for African languages.
- fluency of speech and language technology for these underserved languages, and
- consists of approximately 1,250 hours of transcribed natural speech from a wide
- variety of voices.
- speakers across 40 Sub-Saharan African countries.
- The Waxal TTS dataset is a collection of text-to-speech data in 17 African
- It consists of over 180 hours of high-quality, single-speaker recordings reading phonetically balanced scripts.
- 'speaker_id': '...',
- speaker_id**: Unique identifier for the speaker.
- gender**: Speaker gender ('Male', 'Female', or empty).
- gender**: Speaker gender.
- ASR v2 splits (speaker-disjoint)
- They re-partition the same utterances so that **no speaker
- appears in more than one split**, meaning a model is always evaluated on voices
- Eval speakers also present in train | up to 100 % | **0 %
- Already speaker-disjoint languages (Akan, Amharic, Oromo, Sidama, Tigrinya, Wolaytta)
- Six languages were **already speaker-disjoint in the original (v1) datasets** and did not require a re-split:
- Amharic (`amh`)**, **Oromo (`orm`)**, **Sidama (`sid`)**, **Tigrinya (`tir`)**, and **Wolaytta (`wal`)** (Digital Umuganda) already had 0.00% speaker leakage between `train` and `validation`/`test`.
- Akan (`aka`)** (University of Ghana) already had 0.00% speaker leakage in its `test` split.
- Direct loading for already speaker-disjoint languages (e.g.
- Two utterances are unmapped** -- `kpo_149159` has no `speaker_id` and
- University of Ghana | [UGSpeechData](https://doi.org/10.57760/sciencedb.22298) | `CC BY 4.0`
- Digital Umuganda    | [AfriVoice](DigitalUmuganda/AfriVoice)                   | `CC-BY-SA 4.0`
- title={WAXAL: A Large-Scale Multilingual African Language Speech Corpus},

## Access mentions

- none

## Related identifiers

- UGSpeechData
- DigitalUmuganda/AfriVoice
- original

## Verdict

- verdict: ALLOW
- decided by: Amir-Ivry
- redistribution: (not decided) ()
- reason: WAXAL Lusoga (sog_asr) ASR, pinned to 8 files at commit 5f4d8ca24f2b9d168b2ee545f1febaaff4b40580. Public copy of the project's internal provenance sheet, re-recorded on 2026-12-09 with the same evidence and verdict; split-map note updated the same day (file fetched 2026-12-08, hash-verified and read). Dataset approved by Shinji Watanabe on 2026-12-08. Licence: CC BY-SA 4.0 (stricter of card BY-SA vs paper/blog BY); the project accepts share-alike, so any published model trained on it is CC BY-SA 4.0 with attribution to Makerere University / WAXAL. Accepted documentation gaps (flags): (1) consent stated only in the WAXAL paper s5.2 ('for research release under a permissive license'); no form, ethics approval or scope for commercial use published; (2) whether transcribers worked from an ASR draft is unknown; (3) the source and licence of the images shown to speakers are unknown (images not distributed); (4) the upstream DOI on the card (10.7910/DVN/BEROE0) is wrong: it resolves to an unrelated text corpus, so the Yogera upstream is unverified; (5) speaker ages: Google states on Hugging Face discussion #3 that all voices are adult (18+), with no specific ages; the card has no age field. Conditions: v2 split map only; unlabeled split excluded; clean test subset built and verified by the recipe; test transcripts are public in third-party copies (waxalnet-asr-results, Professor/lusoga-speech-data, mirrors, Yogera CSVs), none used for any text model. Makerere asked about consent and transcription.
- traced upstream:
  - WaxalNLP sog (Makerere University) -> card names 'Yogera Dataset' https://doi.org/10.7910/DVN/BEROE0: CC-BY-SA 4.0 per card. BUT that DOI resolves to 'Multilingual Parallel Text Corpora for East African Languages' (Babirye et al., 2023, CC BY 4.0, text-only xlsx, no Lusoga). The card's upstream link is wrong; Yogera upstream is unverified by DOI.
  - WaxalNLP sog -> (inferred, not stated by card/paper) AI-Lab-Makerere/Yogera-Dataset-Metadata (xog folder): LICENSE CC BY-SA 4.0, https://github.com/AI-Lab-Makerere/Yogera-Dataset-Metadata
  - Yogera -> 'users of the yogera mobile app' (README); consent/ethics/ages not stated: UNKNOWN
  - ASR prompts -> images on >=50 culturally grounded topics (paper s3.1, method after VAANI [17]); image source and licence NOT STATED: UNKNOWN
  - Licence conflict resolved: card YAML/ASR table/Yogera LICENSE say CC BY-SA 4.0, paper s6 and Google Research blog say CC BY 4.0; the stricter CC BY-SA 4.0 applies, and the project's share-alike policy (decided 2026-12-08) accepts it: outputs built from the data are released under CC BY-SA 4.0.
- pages opened:
  - https://arxiv.org/abs/2602.02734
  - https://arxiv.org/html/2602.02734 (v4)
  - https://blog.google/intl/en-africa/company-news/outreach-and-initiatives/introducing-waxal-a-new-open-dataset-for-african-speech-technology/
  - https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/BEROE0
  - https://huggingface.co/api/datasets/google/WaxalNLP (sha, lastModified 2026-09-01, file list)
  - https://huggingface.co/datasets/google/WaxalNLP/blob/5f4d8ca24f2b9d168b2ee545f1febaaff4b40580/README.md
  - https://huggingface.co/datasets/google/WaxalNLP/discussions/3 (via /api/.../discussions/3, read 2026-12-08)
  - https://research.google/blog/waxal-a-large-scale-open-resource-for-african-language-speech-technology/
  - project working record (internal, not public): Shinji Watanabe's dataset approval and the share-alike policy
