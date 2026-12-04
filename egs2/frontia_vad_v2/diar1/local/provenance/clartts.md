# MBZUAI/ClArTTS

- record: https://huggingface.co/datasets/MBZUAI/ClArTTS (huggingface), checked 2026-12-04
- creators: MBZUAI; date 2025-10-01T11:28:43.000Z; access: open
- keys: hf:mbzuai/clartts; 29 file(s)
- flags: 5 upstream mention(s) to trace

## Licence statements

- [permissive] dataset card metadata: cc-by-4.0
- [permissive] file README.md: license: cc-by-4.0
- [permissive] LibriVox public-domain page (upstream): all our recordings are public domain (definitely in the USA); anyone can use all our recordings however they wish (even to sell them)

## Upstream mentions (trace each one)

- text-to-audio
- We present a speech corpus for Classical Arabic Text-to-Speech (ClArTTS) to support the development of end-to-end TTS systems for Arabic.
- The speech is extracted from a LibriVox audiobook, which is then processed, segmented, and manually transcribed and annotated.
- Interspeech 2023 paper: book Kitab Adab al-Dunya w'al-Din by Abu al-Hasan al-Mawardi (972-1058 AD), LibriVox catalogue id 4667, read by Youssef Safiljil; text source ar.wikisource
- transcripts: manual, three annotators, two validation rounds (paper sec. 3)

## Content mentions

- text-to-speech
- We present a speech corpus for Classical Arabic Text-to-Speech (ClArTTS) to support the development of end-to-end TTS systems for Arabic.
- The speech is extracted from a LibriVox audiobook, which is then processed, segmented, and manually transcribed and annotated.
- The final ClArTTS corpus contains about 12 hours of speech from a single male speaker sampled at 40100 kHz.
- Paper:** [ClARTTS: An Open-Source Classical Arabic Text-to-Speech Corpus](https://www.isca-archive.org/interspeech_2023/kulkarni23_interspeech.pdf)
- title={ClArTTS: An Open-Source Classical Arabic Text-to-Speech Corpus},
- booktitle={2023 INTERSPEECH },
- doi={10.21437/Interspeech.2023-2224}

## Access mentions

- none

## Related identifiers

- none

## Verdict

- verdict: ALLOW
- decided by: Claude (proposal, not yet decided)
- redistribution: (not decided) () 
- reason: CC BY 4.0 in HF card (rev 2f6e820). Audio is LibriVox book 4667 (al-Mawardi, Kitab Adab al-Dunya w'al-Din, read by Youssef Safiljil): LibriVox recordings are public domain; the 11th-century text is public domain. Transcripts made manually by three annotators. Credit MBZUAI authors, Interspeech 2023 paper, CC BY 4.0; LibriVox intro/outro segments were removed by the authors.
- traced upstream:
  - ClArTTS -> LibriVox audiobook id 4667 (Interspeech 2023 paper sec. 3; librivox.org API) -> LibriVox: all recordings public domain (librivox.org/pages/public-domain) -> text by al-Mawardi (d. 1058): public domain
- pages opened:
  - https://huggingface.co/datasets/MBZUAI/ClArTTS
  - https://librivox.org/api/feed/audiobooks/?id=4667&format=json
  - https://librivox.org/pages/public-domain/
  - https://www.isca-archive.org/interspeech_2023/kulkarni23_interspeech.pdf
