# NaiveNeuron/SloPalSpeech

- record: https://huggingface.co/datasets/NaiveNeuron/SloPalSpeech (huggingface), checked 2026-12-04
- creators: NaiveNeuron; date 2025-09-24T08:42:00.000Z; access: open
- keys: hf:naiveneuron/slopalspeech; 125 file(s)
- flags: 3 upstream mention(s) to trace

## Licence statements

- [permissive] dataset card metadata: cc-by-4.0
- [permissive] file README.md: license: cc-by-4.0
- [permissive] arXiv 2509.19270 sec. 7: The source parliamentary recordings and transcripts are public government documents with no copyright restrictions. Text corpus and aligned audio released under CC BY 4.0.
- [unknown] Slovak Copyright Act 185/2015 s.5(e) (WIPO Lex): speech presented in discussions on public affairs is not subject to copyright
- [unknown] NR SR (nrsr.sk, tv.nrsr.sk) terms of use: not found

## Upstream mentions (trace each one)

- This dataset contains **aligned and segmented Slovak speech–text pairs** sourced from official plenary session recordings of the **Slovak National Council** (Národná rada Slovenskej republiky).
- Audio scraped to `.mp3` format.
- arXiv 2509.19270 sec. 4.1: reference transcript with word-level timestamps from WhisperX (Whisper variant not named)

## Content mentions

- SloPalSpeech
- automatic-speech-recognition
- speech
- pretty_name: SloPalSpeech
- This dataset contains **aligned and segmented Slovak speech–text pairs** sourced from official plenary session recordings of the **Slovak National Council** (Národná rada Slovenskej republiky).
- It was prepared by collecting raw audio from [MediaPortál NR SR](https://tv.nrsr.sk) and matching it with official full-text transcripts from the [Joint Czech and Slovak Digital Parliamentary Library](https://www.nrsr.sk/dl/).
- Domain**: formal Slovak parliamentary speech
- Use cases**: ASR model fine-tuning, speech research
- Extracted speaker-segmented utterances.
- ds = load_dataset("erikbozik/SloPalSpeech", split="train")
- @misc{božík2025slopalspeech2800hourslovakspeech,
- title={SloPalSpeech: A 2,800-Hour Slovak Speech Corpus from Parliamentary Data},

## Access mentions

- none

## Related identifiers

- none

## Verdict

- verdict: UNCLEAR
- decided by: Claude (proposal, not yet decided)
- redistribution: (not decided) () 
- reason: CC BY 4.0 on HF card (rev c8a0ee1); paper sec. 7 claims the source recordings and transcripts are public government documents with no copyright restrictions. Slovak Copyright Act 185/2015 s.5(e) does exclude speeches in public-affairs discussions from copyright, but the National Council's rights as maker of the audiovisual recordings (tv.nrsr.sk) are not addressed and no NR SR terms of use were found. Transcript timing from WhisperX (Whisper, MIT). Resolves to ALLOW if NR SR reuse terms for MediaPortál recordings are found.
- traced upstream:
  - SloPalSpeech -> Slovak National Council plenary recordings (tv.nrsr.sk) + transcripts (nrsr.sk/dl) -> speeches free under s.5(e) Act 185/2015; recording-maker rights / NR SR terms NOT VERIFIED
  - alignment -> WhisperX (Whisper; MIT) (arXiv 2509.19270 sec. 4.1)
- pages opened:
  - https://arxiv.org/html/2509.19270
  - https://huggingface.co/datasets/NaiveNeuron/SloPalSpeech
  - https://www.wipo.int/wipolex/en/text/451098
