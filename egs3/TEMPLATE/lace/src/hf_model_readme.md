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
output = model({"audio": "speech.wav"})  # a path, a (rate, samples) pair, or an array
audio = output["resyn_audio"]  # the resynthesized Audio: audio.array (float32) at audio.rate
```

The input is encoded with the LACE codec at its compression rate and decoded
back; it is resampled to the codec's rate and averaged to one channel before
encoding.

Any `LACEAudioCoding` argument replaces the packed one, for example the
compression rate:

```python
model = InferenceModel.from_pretrained(${usage_model_args}, rate=0.25)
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

### Citing LACE

```
@inproceedings{trachu2026lace,
  title     = {{LACE}: Layer-Wise Compression for Dynamic Frame Rate Codecs},
  author    = {Trachu, Thanapat and Cornell, Samuele and Chen, William and Watanabe, Shinji},
  booktitle = {Proc. IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2609.17509}
}
```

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
