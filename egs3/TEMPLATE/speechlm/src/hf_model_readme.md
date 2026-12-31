---
tags:
- espnet
- speechlm
- ${system}
- ${corpus}
license: ${license}
---

# ESPnet3 SpeechLM model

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
result = model(
    {
        "prompt": "Describe what happens in this recording.",
        "system": "You are an audio understanding assistant.",
    }
)
text = result["text"]
```

For audio-understanding checkpoints, also include `"speech": "recording.wav"` in the input dict. For audio-generation checkpoints, the returned dict also contains `result["audio"]` (`audio.array` at `audio.rate`).

`InferenceModel.from_pretrained()` loads the checkpoint locally in-process via `LocalBagpiper`. For high-throughput serving, run the [ESPnet vLLM fork](https://github.com/espnet/vllm) and connect with `espnet3.systems.speechlm.src.inference.from_server()`.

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
