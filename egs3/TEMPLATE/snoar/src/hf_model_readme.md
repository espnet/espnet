---
tags:
- espnet
- speech-enhancement
- ${system}
- ${corpus}
license: ${license}
---

# ESPnet3 SNOAR speech enhancement model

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

```bash
espnet3 snoar enhance noisy.wav -o enhanced.wav --model ${hf_repo}
```

```python
from espnet3.publication import InferenceModel

model = InferenceModel.from_pretrained(${usage_model_args})
result = model({"speech": "noisy.wav"})  # a path, a (rate, samples) pair, or an array
enhanced = result["enhanced"]  # audio.array at audio.rate
```

The network is the bundled `export` directory (`config.yaml`, `model.pth`,
`snoar.yaml`): an ordinary ESPnet2 enhancement model plus the SNOAR readout.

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

## Citation

```bibtex
@article{cornell2026snoar,
  title={{SNOAR}: Self-training with Noise filtering, Observation adding, and
    Remixing for Speech Denoising Without Clean References},
  author={Cornell, Samuele and Maciejewski, Matthew},
  journal={arXiv preprint arXiv:2610.20863},
  year={2026}
}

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
