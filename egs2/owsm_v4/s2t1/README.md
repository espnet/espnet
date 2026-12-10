# OWSM v4

The [Open Whisper-style Speech Model (OWSM)](https://www.wavlab.org/activities/2024/owsm/) project develops fully open speech foundation models using publicly available data and open-source toolkits.

OWSM v4 significantly outperforms previous versions in multilingual tasks. It is trained on a [clean version of YODAS](https://huggingface.co/datasets/espnet/yodas_owsmv4) along with previous OWSM data. Please refer to our paper for more details about the training process: https://arxiv.org/abs/2506.00338

Note: OWSM v4 applies 8 times subsampling (instead of 4 times in OWSM v3.1) to the log Mel features, leading to a final resolution of 80 ms in the encoder.
When running inference, keep `maxlenratio` at its default of `0.0` and avoid smaller positive values such as `0.5`, which can truncate the output. `0.0` gives the same maximum output length as `1.0` (the number of encoder frames), and it also enables the end detection of the beam search, so decoding stops early once the search has converged instead of running to the maximum length.

## Results

Please refer to our paper for comprehensive evaluations. Below are some notable results.

### Language Identification

![Language identification accuracy](local/lid-result.png)


### English ASR

![English ASR WER vs inference speed](local/en-asr.png)

### Multilingual ASR

![Multilingual ASR WER](local/fleurs.png)


## Data Cleaning

As presented in Section 2.1 of [our paper](https://arxiv.org/abs/2506.00338), we conducted three-stage data cleaning from the original [YODAS2](https://huggingface.co/datasets/espnet/yodas2) dataset.
- Resegmentation (Section 2.1.1 in the paper)
- LID-based filtering (Section 2.1.2)
- CTC-score-based filtering (Section 2.1.3)

To get started, download the YODAS2 dataset to a local directory and create a text file containing paths to all data files that need to be processed. For example, we create `data_reseg/json_files.txt`:
```
/work/hdd/bbjs/shared/corpora/yodas2/data/af000/text/00000000.json
/work/hdd/bbjs/shared/corpora/yodas2/data/af000/text/00000001.json
/work/hdd/bbjs/shared/corpora/yodas2/data/am000/text/00000000.json
/work/hdd/bbjs/shared/corpora/yodas2/data/am000/text/00000001.json
...
```

Then, pass the file list to `local/data.sh` which will filter the data and convert the processed version in Kaldi style for later training.

### Stage 1: Resegmentation

YODAS provides unsegmented long-form recordings, each of them is accompanied by a list of text transcriptions annotated with start and end timestamps. However, these timestamps can be inaccurate. Consequently, our first step is to realign the audio and text using the CTC segmentation algorithm.

We first launch parallel jobs for CTC segmentation in `local/ctc_seg.py`, and then resegment the short utterances into long-form utterances up to 30 seconds in `local/get_longform_from_reseg.py`. This makes the training data consistent with the Whisper-style training.

### Stage 2: LID-based filtering

We observe that certain utterances have incorrect language labels. To address this issue, we perform language identification on both audio and text using public models using `local/lid.py`. Then, we remove utterances where the language label does not match the identified language from either audio or text, as implemented in `local/filter_lid.py`.

### Stage 3: CTC-score-based filtering

The CTC segmentation algorithm assigns a score to each utterance, which indicates the confidence of the segmentation. We filter out utterances with low CTC scores using `local/filter_score.py`. The CTC confidence score is language-dependent; therefore, we rank the scores of short utterances within each language and select a relative threshold (quantile).

Finally, we convert the filtered data into Kaldi format using `local/convert_to_kaldi.py`. The resulting data is stored in `data`.

## Open ASR Leaderboard evaluation

The 7 public English short-form datasets averaged by the [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) (`openasr_ami_cleaned`, `openasr_earnings22_chunked`, `openasr_gigaspeech_cleaned`, `openasr_monsoon_en_in`, `openasr_spgispeech`, `openasr_urgent2024`, `openasr_voxpopuli_cleaned_aa`) are integrated directly into `run.sh` and `local/data.sh` using standard ESPnet stages (stage 1 → 3 → 12 → 13).

### Prerequisites

```bash
pip install datasets openai-whisper
```

(`openai-whisper` is optional for stage 13: if absent, `local/score.sh` logs a warning and skips Open ASR Leaderboard scoring without failing `sclite`.)

### Running via `run.sh`

```bash
# Stage 1: prepare the 7 public Open ASR Leaderboard test sets in Kaldi format
./run.sh --stage 1 --stop_stage 1 \
    --local_data_opts "--stage 5 --stop_stage 5"

# Stages 3, 12, 13: dump features, decode with a pretrained checkpoint, and score
OPENASR_SETS="openasr_ami_cleaned openasr_earnings22_chunked openasr_gigaspeech_cleaned openasr_monsoon_en_in openasr_spgispeech openasr_urgent2024 openasr_voxpopuli_cleaned_aa"

# Encoder-decoder (OWSM v4 medium 1B, hybrid CTC/attention beam search)
./run.sh --stage 3 --stop_stage 13 --skip_train true \
    --download_model espnet/owsm_v4_medium_1B \
    --test_sets "${OPENASR_SETS}" \
    --inference_config conf/decode_openasr.yaml \
    --batch_size 64 \
    --inference_nj 8

# CTC-only (OWSM-CTC v4 1B, best-path decode_long)
./run.sh --stage 3 --stop_stage 13 --skip_train true \
    --download_model espnet/owsm_ctc_v4_1B \
    --test_sets "${OPENASR_SETS}" \
    --inference_config conf/decode_openasr.yaml \
    --batch_size 16 \
    --inference_nj 8
```

Stage 13 runs `local/score.sh` after `sclite` to compute Open ASR Leaderboard WER on the 7 `openasr_*` test sets (Whisper's `EnglishTextNormalizer`, empty normalized references dropped, session-level merge for `openasr_earnings22_chunked`, corpus WER), writing `<s2t_exp>/<inference_tag>/<set>/score_open_asr/result.txt` and `<s2t_exp>/RESULTS_open_asr.md`. Because `openasr_earnings22_chunked` has full-session references rather than per-chunk references (`utt2session` / `session_text`), stage 13 skips per-utterance `sclite` (`RESULTS.md`) for it; check `RESULTS_open_asr.md` for its session-merged WER.

### H200 Benchmark Results (`float32`, WER % / RTFx)

| Dataset | `owsm_ctc_v4_1B` (`decode_long`) | `owsm_v4_medium_1B` (`beam=5, ctc=0.1, bs=64`) | `owsm_v4_medium_1B` (`beam=5, ctc=0.0, bs=32`) |
| :--- | ---: | ---: | ---: |
| `openasr_ami_cleaned` | 10.09 (72.7x) | 10.55 (7.8x) | 10.63 (4.4x) |
| `openasr_earnings22_chunked` | 9.94 (286.0x) | 9.33 (34.1x) | 9.61 (35.8x) |
| `openasr_gigaspeech_cleaned` | 9.55 (132.1x) | 9.35 (21.3x) | 9.48 (14.9x) |
| `openasr_monsoon_en_in` | 5.68 (189.4x) | 6.84 (15.5x) | 6.96 (13.5x) |
| `openasr_spgispeech` | 2.40 (178.9x) | 2.20 (33.2x) | 2.21 (35.6x) |
| `openasr_urgent2024` | 16.31 (136.4x) | 16.39 (25.9x) | 16.71 (17.7x) |
| `openasr_voxpopuli_cleaned_aa` | 4.14 (221.7x) | 3.90 (29.2x) | 4.14 (34.9x) |
| **7-dataset average** | **8.30%** | **8.37%** | **8.53%** |

## OWSM series

### Encoder-decoder OWSM

| Name | Size | Hugging Face Repo |
| :--- | ---: | :---------------- |
| OWSM v3.1 base | 101M | https://huggingface.co/espnet/owsm_v3.1_ebf_base |
| OWSM v3.1 small | 367M | https://huggingface.co/espnet/owsm_v3.1_ebf_small |
| OWSM v3.1 medium | 1.02B | https://huggingface.co/espnet/owsm_v3.1_ebf |
| OWSM v3.2 small | 367M | https://huggingface.co/espnet/owsm_v3.2 |
| OWSM v4 base | 102M | https://huggingface.co/espnet/owsm_v4_base_102M |
| OWSM v4 small | 370M | https://huggingface.co/espnet/owsm_v4_small_370M |
| OWSM v4 medium | 1.02B | https://huggingface.co/espnet/owsm_v4_medium_1B |


### CTC-based OWSM

| Name | Size | Hugging Face Repo |
| :--- | ---: | :---------------- |
| OWSM-CTC v3.1 medium | 1.01B | https://huggingface.co/espnet/owsm_ctc_v3.1_1B |
| OWSM-CTC v3.2 medium | 1.01B | https://huggingface.co/espnet/owsm_ctc_v3.2_ft_1B |
| OWSM-CTC v4 medium | 1.01B | https://huggingface.co/espnet/owsm_ctc_v4_1B |


### vLLM inference

The [ESPnet vLLM fork](https://github.com/espnet/vllm) runs encoder-decoder OWSM with ESPnet's own frontend and encoder and a vLLM decoder with paged KV caches. Export a native checkpoint and run it by following the fork's [OWSM guide](https://github.com/espnet/vllm/blob/main/examples/espnet/OWSM.md). Before you use it, note these limits from that guide:

- **Checkpoints.** The fork checks nine public checkpoints on H100 in float32 with `TRITON_ATTN`: v1, v2, v2 E-Branchformer, v3, v3.1 E-Branchformer small, v3.2, and v4 base/small/medium. BF16 with FlashAttention has not matched native tokens and log-probabilities. CTC-based OWSM is a different architecture, and the fork rejects it.
- **Decoding.** The fork supports greedy autoregressive decoding and sampling, but it does not implement hybrid CTC/attention beam search, external language-model fusion, timestamp pairing filters, or long-form segmentation. It is therefore not a drop-in replacement for every native decoding configuration. Its reported greedy-token agreement under the validated settings does not establish equivalence to the decoding settings used for the results above.
- **Input length.** By default, clips are padded to the 30-second training window, and longer clips are rejected. Split long recordings first.


### Citations

#### OWSM v4

```BibTex
@inproceedings{owsm-v4,
  title={{OWSM} v4: Improving Open Whisper-Style Speech Models via Data Scaling and Cleaning},
  author={Yifan Peng and Shakeel Muhammad and Yui Sudo and William Chen and Jinchuan Tian and Chyi-Jiunn Lin and Shinji Watanabe},
  booktitle={Proceedings of the Annual Conference of the International Speech Communication Association (INTERSPEECH)},
  year={2025},
}
```

#### OWSM-CTC

```BibTex
@inproceedings{owsm-ctc,
    title = "{OWSM}-{CTC}: An Open Encoder-Only Speech Foundation Model for Speech Recognition, Translation, and Language Identification",
    author = "Peng, Yifan  and
      Sudo, Yui  and
      Shakeel, Muhammad  and
      Watanabe, Shinji",
    booktitle = "Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)",
    year = "2024",
    month= {8},
    url = "https://aclanthology.org/2024.acl-long.549",
}
```

#### OWSM v3.1 and v3.2

```BibTex
@inproceedings{owsm-v32,
  title={On the Effects of Heterogeneous Data Sources on Speech-to-Text Foundation Models},
  author={Jinchuan Tian and Yifan Peng and William Chen and Kwanghee Choi and Karen Livescu and Shinji Watanabe},
  booktitle={Proceedings of the Annual Conference of the International Speech Communication Association (INTERSPEECH)},
  year={2024},
  month={9},
  pdf="https://arxiv.org/pdf/2406.09282"
}
@inproceedings{owsm-v31,
  title={{OWSM v3.1: Better and Faster Open Whisper-Style Speech Models based on E-Branchformer}},
  author={Yifan Peng and Jinchuan Tian and William Chen and Siddhant Arora and Brian Yan and Yui Sudo and Muhammad Shakeel and Kwanghee Choi and Jiatong Shi and Xuankai Chang and Jee-weon Jung and Shinji Watanabe},
  booktitle={Proceedings of the Annual Conference of the International Speech Communication Association (INTERSPEECH)},
  year={2024},
  month={9},
  pdf="https://arxiv.org/pdf/2401.16658",
}
```

#### Initial OWSM (v1, v2, v3)

```BibTex
@inproceedings{owsm,
  title={Reproducing Whisper-Style Training Using An Open-Source Toolkit And Publicly Available Data},
  author={Yifan Peng and Jinchuan Tian and Brian Yan and Dan Berrebbi and Xuankai Chang and Xinjian Li and Jiatong Shi and Siddhant Arora and William Chen and Roshan Sharma and Wangyou Zhang and Yui Sudo and Muhammad Shakeel and Jee-weon Jung and Soumi Maiti and Shinji Watanabe},
  booktitle={Proceedings of the IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)},
  year={2023},
  month={12},
  pdf="https://arxiv.org/pdf/2309.13876",
}
```

## Optional Miles RL stage

Stage 18 adds native WER GRPO using the unchanged Miles library and persistent
SGLang rollout. The main configurations are
`conf/rl_miles_wer_1gpu.yaml` (one H100, collocated) and
`conf/rl_miles_wer_2gpu_async.yaml` (one learner plus one rollout H100).
Both use 32 prompts × 8 candidates and five default updates.

Prepare independent LibriSpeech train/dev splits with the ordinary data recipe,
then follow the shared [prepare/train/evaluate guide](../../../espnet2/rl/README.md)
and [environment setup](../../../espnet2/rl/ENVIRONMENT.md). The canonical entry
is `python -m espnet2.bin.rl_train`; the recipe stage forwards to it:

```bash
./run.sh --stage 18 --wav-scp /path/to/train/wav.scp --text /path/to/train/text \
  --train-config /path/to/owsm/config.yaml --checkpoint /path/to/owsm/model.pth
```

For combined supervised/RL execution, explicitly include 18 in the stage range
and pass separate `--rl-wav-scp`, `--rl-text`, `--rl-train-config` and
`--rl-checkpoint` options. Ordinary supervised execution stays unchanged; if it
fails, RL is not started. A prepared `--rl-manifest` can replace data conversion.
The original model configuration/checkpoint is always explicit.

OWSM base keeps reference/Adam/native scoring on the learner GPU. The declared
rollout memory fraction bounds its collocated engine. The optional
`conf/rl_miles_wer_vllm.yaml` is an advanced backend with its own source,
interpreter and acceptance requirements. OWSM-CTC needs a separate policy.
One-/two-H100 200-update runs establish an engineering path, without a demonstrated
held-out WER improvement; new checkpoints/layouts need their own acceptance.
Those runs used earlier frozen revisions. Three-update one- and two-GPU runs of
the current code matched the revision before the refactor within run-to-run GPU
nondeterminism, and the evaluator's greedy and sampled outputs were identical;
the 200-update runs have not been repeated.

`conf/rl_miles_longform_wer_1gpu.yaml` and
`conf/rl_miles_longform_wer_2gpu_async.yaml` train the `longform_wer` reward.
OWSM v4 reads a fixed audio window and raises on longer audio instead of
truncating it, so long-form items must fit that window. Measured on OWSM v4 and
LibriSpeech: the window is 30 seconds, utterances average 12.75 s, so
`--concatenate 8` produces 114-second items that cannot be read, and a 200-word
floor is unreachable — 30 seconds caps a reference at roughly 84 words. Packing
two or three utterances per item reaches about 70 words, which is still 2-3x the
single-utterance baseline and is enough to expose the early-stop and looping
failures this reward separates. Genuinely long-form audio needs a family without
a fixed window, or explicit offline segmentation; that is not what this reward
alone buys. `local/pack_longform.py` packs items by a duration budget; the
[shared guide](../../../espnet2/rl/README.md) shows its use.

## RL results

OWSM v4 base on LibriSpeech, 200 GRPO updates per run on one GPU. "Before" is
update 0 and "after" is update 200, scored on the same held-out items; training and
held-out speakers are disjoint. Sampled rows draw 4 hypotheses per item (top_p 1.0,
top_k -1, seed 0) and report pooled corpus WER. Temperature 1.0 is the setting the
training reward samples at. The long-form run packs utterances into items of at most
29 seconds (2015 training items, 633 held-out items).

| Config | Held-out set | Decoding | WER before | WER after | Paired change |
| --- | --- | --- | ---: | ---: | --- |
| `conf/rl_miles_wer_1gpu.yaml` | 2674 utterances, 53877 reference words | greedy | 4.0036% | 4.0128% | +0.0093 pp, 95% CI [-0.0667, +0.0857], Wilcoxon p=0.738 |
| same | same | sampled, T=0.3 | 4.201% | 4.083% | -0.118 pp |
| same | same | sampled, T=0.6 | 4.496% | 4.377% | -0.119 pp |
| same | same | sampled, T=1.0 | 26.5252% | 9.5454% | -16.98 pp, 95% CI [-17.36, -16.60] |
| `conf/rl_miles_longform_wer_1gpu.yaml` | 633 packed items, 45568 reference words | greedy | 3.6758% | 3.6605% | -0.0154 pp, 95% CI [-0.095, +0.071], Wilcoxon p=0.738 |
| same | same | sampled, T=0.3 | 3.825% | 3.741% | -0.084 pp |
| same | same | sampled, T=0.6 | 4.170% | 3.992% | -0.177 pp |
| same | same | sampled, T=1.0 | 33.179% | 9.655% | -23.524 pp |

What this shows: under temperature-1.0 sampling, pooled WER falls at every one of
the five checkpoints (updates 0, 50, 100, 150, 200) on both tasks. A second
200-update short-utterance run reached 9.397% against 9.545%, and a second sampling
seed moved the short-utterance numbers by 0.13-0.63 pp. On the packed set,
hypotheses that failed to terminate under sampling went from 10 to 0.

What this does not show: any improvement in greedy decoding. Greedy WER is unchanged
on both tasks (460 of the 633 packed items transcribe identically before and after),
because the base model's most likely output was already correct and RL concentrated
the sampling distribution onto that unchanged output. The worst of the 4 draws
improved most (-28.50 pp short, -41.37 pp packed) and the best improved least
(-7.93 pp, -12.36 pp); on the packed set greedy decoding after RL (3.6605%) is still
better than the best of 4 samples (5.916%). The gain is also confined to the training
temperature: at T=0.3 and T=0.6 the base model's sampled WER was already 1.04-1.13
times its greedy WER and RL changed it by 0.08-0.18 pp. These runs are therefore not
evidence of a WER gain at any decoding setting one would deploy.
