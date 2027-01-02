---
tags:
- espnet
- ${system}
- automatic-speech-recognition
language: xog
license: cc-by-sa-4.0
datasets:
- google/WaxalNLP
---

# ESPnet3 ASR model: WAXAL Lusoga, E-Branchformer from scratch

Lusoga (Soga) speech recognition, trained from scratch on about 39.5 hours of
WAXAL Lusoga (`google/WaxalNLP`, commit 5f4d8ca, v2 split after cleaning)
with the ESPnet3 recipe `${recipe}`.

## Licence and attribution

The model is released under CC BY-SA 4.0, the licence of its training data:
WAXAL, Lusoga data from Makerere University (arXiv:2602.02734). Accepted
documentation gaps of the data (consent described only in the WAXAL paper;
whether transcribers corrected an automatic draft is not stated; licence
statements differ, the stricter is followed; test transcripts are public in
third-party copies) are listed in the recipe's `src/DATA.md`.

## Model

- Repository: `${hf_repo}`
- Recipe: `${recipe}`
- System: `${system}`
- Created: `${created_at}`
- Git: `${git_head}`

${model_summary_section}

## Usage

```python
from espnet3.publication import InferenceModel

model = InferenceModel.from_pretrained(${usage_model_args})
result = model({"speech": "speech.wav"})
print(result["text"])
```

Input: 16 kHz mono speech. Output: normalized Lusoga text (lowercase, no
punctuation).

${results_section}
${results_note}

Test sets: `test_official` is the whole published v2 test split (793 clips,
32 speakers, none in training); `test_clean` (782 clips) is the same after the
recipe's cleaning. WER is much higher than CER partly because the transcripts
spell many words both with `n` and with `nh`.

Trained with SpecAugment off: with the default SpecAugment, training on this
corpus did not learn (see the recipe README).

## Training config

The training configuration is `conf/training.yaml` of the recipe
`${recipe}`; the packed `config.yaml` is the one the model was trained with.
(The resolved configuration is not inlined here because it contains local
paths of the training machine.)

### Citing ESPnet

```
@inproceedings{watanabe2018espnet,
  author={Shinji Watanabe and Takaaki Hori and Shigeki Karita and Tomoki Hayashi and
    Jiro Nishitoba and Yuya Unno and Nelson Yalta and Jahn Heymann and Matthew Wiesner
    and Nanxin Chen and Adithya Renduchintala and Tsubasa Ochiai},
  title={{ESPnet}: End-to-End Speech Processing Toolkit},
  year={2018},
  booktitle={Proceedings of Interspeech},
  pages={2207--2211},
  doi={10.21437/Interspeech.2018-1456}
}
```
