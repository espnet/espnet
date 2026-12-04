# MahtaFetrat/Mana-TTS

- record: https://huggingface.co/datasets/MahtaFetrat/Mana-TTS (huggingface), checked 2026-12-04
- creators: MahtaFetrat; date 2025-07-12T12:32:59.000Z; access: open
- keys: hf:mahtafetrat/mana-tts; 79 file(s)
- flags: CONFLICT between licence statements; restrictive class: restricted; 11 upstream mention(s) to trace; access terms to read

## Licence statements

- [permissive] dataset card metadata: cc0-1.0
- [permissive] file README.md: license: cc0-1.0
- [unknown] file README.md: Released under the permissive **CC-0 license**, this dataset is freely usable for both educational and commercial purposes.
- [unknown] file README.md: License
- [unknown] file README.md: This dataset is released under the **[CC-0 1.0 license](https://creativecommons.org/publicdomain/zero/1.0/)**.
- [unknown] file README.md: We extend our deepest gratitude to **[Nasl-e-Mana](https://naslemana.com/)**, the monthly magazine of Iran’s blind community, for their generosity in releasing this data under **CC-0**.
- [unknown] NAACL 2025 paper / arXiv 2409.07259 sec. 3: published under the CC-0 1.0 license with the consent of its owners
- [restricted] naslemana.com footer (upstream site): © All Rights Reserved.

## Upstream mentions (trace each one)

- tts
- tts-dataset
- mana-tts
- Collected from **[Nasl-e-Mana](https://naslemana.com/)** magazine, the dataset covers a diverse range of topics, making it ideal for training robust **text-to-speech (TTS) models**.
- dataset = load_dataset("MahtaFetrat/Mana-TTS",
- wget https://huggingface.co/datasets/MahtaFetrat/Mana-TTS/resolve/main/dataset/dataset_part_001.parquet
- Trained TTS Model
- A **Tacotron2-based TTS model** trained on ManaTTS is available on Hugging Face.
- title = "{M}ana{TTS} {P}ersian: A Recipe for Creating {TTS} Datasets for Lower-Resource Languages",
- arXiv 2409.07259: transcripts = magazine text matched to audio with five open-access Persian ASR models (Table 11, not read) and Spleeter/Hazm/parsi-io/Pydub
- narration: a single female speaker of the magazine; other speakers' files removed manually

## Content mentions

- text-to-speech
- speech-synthesis
- speech-processing
- speech-dataset
- speech-corpus
- persian-speech
- text-to-speech-dataset
- speech-data-collection
- ManaTTS-Persian-Speech-Dataset
- ManaTTS** is the largest publicly available single-speaker Persian corpus, comprising over **114 hours** of high-quality audio (sampled at **44.1 kHz**).
- Collected from **[Nasl-e-Mana](https://naslemana.com/)** magazine, the dataset covers a diverse range of topics, making it ideal for training robust **text-to-speech (TTS) models**.
- For the full codebase, visit the **[ManaTTS GitHub repository](https://github.com/MahtaFetrat/ManaTTS-Persian-Speech-Dataset)**.
- Misuse—including voice impersonation, identity theft, or fraudulent activities—is strictly prohibited.
- Their commitment to open collaboration has been pivotal in advancing Persian speech synthesis.
- [ManaTTS Github Repository](https://github.com/MahtaFetrat/ManaTTS-Persian-Speech-Dataset/tree/main)

## Access mentions

- By using this dataset, you agree to uphold **integrity and privacy standards**.
- For questions, contact the maintainers.

## Related identifiers

- none

## Verdict

- verdict: ALLOW
- decided by: Claude (proposal, not yet decided)
- redistribution: (not decided) () 
- reason: CC0 1.0 in HF card metadata and prose, GitHub README, and the NAACL 2025 paper ('published under the CC-0 1.0 license with the consent of its owners'). Conflict to report: naslemana.com footer says '© All Rights Reserved'; the magazine's grant is documented only by the dataset authors (paper, card), no statement from Nasl-e-Mana seen. Card adds an ethical-use notice (no impersonation/fraud), satisfiable. Not gated (HF API gated=false, rev 698f7f7).
- traced upstream:
  - Nasl-e-Mana magazine audio (single female narrator) -> magazine owners consented to CC0 per NAACL 2025 paper sec. 3 / acknowledgements -> ManaTTS CC0; site footer '© All Rights Reserved' (generic notice) unresolved
  - transcripts: magazine text aligned with five open Persian ASR models (paper Table 11 not read); VAD uses timings only
- pages opened:
  - https://arxiv.org/html/2409.07259v1
  - https://huggingface.co/datasets/MahtaFetrat/Mana-TTS
  - https://naslemana.com/
  - https://raw.githubusercontent.com/MahtaFetrat/ManaTTS-Persian-Speech-Dataset/main/README.md
