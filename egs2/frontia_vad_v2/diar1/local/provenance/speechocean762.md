# jimbozhang/speechocean762

- record: https://github.com/jimbozhang/speechocean762 (github), checked 2026-12-04
- creators: jimbozhang; date 2025-10-26T03:29:44Z; access: open
- keys: gh:jimbozhang/speechocean762, hf:mispeech/speechocean762, prefix:https://openslr.elda.org/resources/101/, prefix:https://us.openslr.org/resources/101/, prefix:https://www.openslr.org/resources/101/; 6 file(s)
- flags: CONFLICT between licence statements; restrictive class: NC

## Licence statements

- [NC] file README.md: It is available for free download for both commercial and non-commercial purposes.
- [permissive] OpenSLR 101 page: License: Attribution 4.0 International (CC BY 4.0)
- [NC] GitHub repo licence field: none (no LICENSE file); README: available for free download for both commercial and non-commercial purposes

## Upstream mentions (trace each one)

- none

## Content mentions

- speechocean762: A non-native English corpus for pronunciation scoring task
- [![huggingface](https://img.shields.io/badge/HuggingFace-Datasets-ffcc66)](https://huggingface.co/datasets/mispeech/speechocean762)
- [![kaldi](https://img.shields.io/badge/Baseline-Kaldi-8c6434)](https://github.com/kaldi-asr/kaldi/tree/master/egs/gop_speechocean762)
- [![kaldi](https://img.shields.io/badge/Benchmark-paperswithcode-1aa2a5)](https://paperswithcode.com/dataset/speechocean762)
- >>> testset = load_dataset("mispeech/speechocean762", split="test")
- 'speaker': '0003',
- The speaker variety encompasses young children and adults.
- All the speakers are non-native, and their mother tongue is Mandarin.
- Half of the speakers are Children, and the others are adults.
- 0: no voice
- 4-5: the speech is a little influent, with many pauses, repetition, and stammering
- 0-3: intermittent, very influent speech, with lots of pauses, repetition, and stammering
- 9-10: Correct intonation at a stable speaking speed, speak with cadence, and can speak like a native
- 7-8:  Nearly correct intonation at a stable speaking speed, nearly smooth and coherent, but with little stammering and few pauses
- 5-6: Unstable speech speed, many stammering and pauses with a poor sense of rhythm
- 3-4: Unstable speech speed, speak too fast or too slow, without the sense of rhythm
- If you don't want to use the [Datasets](https://huggingface.co/datasets/mispeech/speechocean762) by Hugging Face, you can clone this corpus and use it in your own way.
- ├── SPEAKER0001
- ├── SPEAKER0003
- └── SPEAKER0005
- @inproceedings{zhang2021speechocean762,
- title={speechocean762: An Open-Source Non-native English Speech Corpus For Pronunciation Assessment},
- author={Zhang, Junbo and Zhang, Zhiwen and Wang, Yongqing and Yan, Zhiyong and Song, Qiong and Huang, Yukai and Li, Ke and Povey, Daniel and Wang, Yujun},
- Interspeech 2021},
- Half of the speakers are children; consent terms not stated on OpenSLR or GitHub

## Access mentions

- none

## Related identifiers

- original distributor: https://www.openslr.org/101/ (speechocean762.tar.gz, 520 MB)

## Verdict

- verdict: ALLOW
- decided by: Claude (proposal, not yet decided)
- redistribution: (not decided) () 
- reason: CC BY 4.0 on the original distributor page (OpenSLR 101); GitHub README: free for commercial and non-commercial purposes (the sheet's NC flag is a regex false positive on that sentence). GitHub repo has no LICENSE file; the OpenSLR statement governs. Speechocean's own recordings of Mandarin-L1 speakers; half are children and consent terms are not stated anywhere read. Credit Zhang et al. Interspeech 2021, CC BY 4.0.
- traced upstream:
  - speechocean762 -> recordings made by Speechocean (paper authors' company), not derived from other media -> CC BY 4.0, https://www.openslr.org/101/
- pages opened:
  - https://github.com/jimbozhang/speechocean762
  - https://www.openslr.org/101/
