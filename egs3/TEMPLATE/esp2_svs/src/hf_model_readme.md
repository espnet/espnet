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
import numpy as np

from espnet3.publication import InferenceModel

model = InferenceModel.from_pretrained(${usage_model_args})
# Two notes in the form an item of the recipe dataset holds them: the phoneme
# label is (start/end times in seconds, phonemes), and the music score is
# (tempo, notes of [start, end, lyric, MIDI pitch, phonemes]).
label = (
    np.array([[0.0, 0.09], [0.09, 0.23], [0.23, 0.26], [0.26, 0.39]]),
    ["y", "v", "l", "in"],
)
score = (59, [[0.0, 0.23, "y_v", 60, "y_v"], [0.23, 0.39, "l_in", 62, "l_in"]])
output = model({"label": label, "score": score, "sids": 0})
audio = output["wav"]  # an Audio: audio.array (float32) at audio.rate
```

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
