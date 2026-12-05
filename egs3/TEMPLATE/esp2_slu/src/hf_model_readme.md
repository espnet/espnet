---
tags:
- espnet
- ${system}
- ${corpus}
language: ${lang}
license: ${license}
---

# ESPnet3 ${system} model

${description}

## Model

- Repository: `${hf_repo}`
- Recipe: `${recipe}`
- Corpus: `${corpus}`
- System: `${system}`
- Creator: `${creator}`
- Created: `${created_at}`
- Branch: `${git_branch}`
- Git: `${git_head}` (${git_dirty})
- Origin: ${git_origin}

${model_summary_section}
${model_detail_section}

## Usage

```python
from espnet3.publication import InferenceModel

model = InferenceModel.from_pretrained(${usage_model_args})
result = model({"speech": "speech.wav"})
print(result["hyp_intent"], result["hyp_transcript"])
```

## Inference

The model predicts the intent label as the first token of the decoded
sequence and the transcript after it, so one hypothesis carries both.
`SLUInferenceRunner` splits it into `hyp_intent` and `hyp_transcript`; scoring
the raw `hyp` against a reference transcript would charge the intent label as
a word error.

A two-pass configuration also reads a `transcript` input, which its
post-decoder encodes. Pass it alongside the audio, and decode with the
inference config the model was trained against: a model trained on first-pass
hypotheses but scored against reference transcripts is being measured under a
condition it never saw.

## Packaging

- Bundle: `${pack_name}`
- Exp dir: `${exp_dir}`
- Strategy: `${pack_strategy}`

${results_section}
${results_note}

## Training config

<details><summary>expand</summary>

```
${train_config}
```

</details>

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
