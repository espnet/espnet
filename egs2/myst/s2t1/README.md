# MyST s2t1 recipe

Parameter-efficient fine-tuning (PEFT) of
[OWSM v3.1](https://huggingface.co/espnet/owsm_v3.1_ebf) on the
[MyST corpus](https://catalog.ldc.upenn.edu/LDC2021S05) of children's speech.

Get the corpus from LDC and set `MYST` in `db.sh` as described in
[../asr1](../asr1). Then:

```bash
./run.sh                                                       # SSVD
./run.sh --s2t_config conf/tuning/peft_tuning_owsm_lora.yaml   # another backend
```

## Data

`local/data.sh` prepares the data of `../asr1`, transcribes them with Whisper
large-v2, and removes an utterance if

- its transcript has a `<DISCARD>`, `<NO_SIGNAL>` or `<SILENCE>` label,
- its transcript has fewer than three words, or
- the word error rate of Whisper against the transcript is higher than 50%.

OWSM decodes audio longer than 30 s with timestamps, so it must not forget them in
fine-tuning. `local/add_timestamps.py` aligns the words of the training and
development data with the CTC head of
[OWSM v4 base](https://huggingface.co/espnet/owsm_v4_base_102M). It also cuts
utterances longer than 30 s at pauses, which the papers leave out. Half of the
training examples use the timestamps (`time_apply_prob`). To train without them,
use `--train_set train_filter --valid_set dev_filter`.

The choice of the utterances follows [4], which [2] uses with Whisper large-v2.
The papers do not give all the decoding options, so the numbers of utterances can
differ slightly from those of [2]: 55,703 (train), 9,047 (dev) and 10,328 (test).
Compare them before comparing error rates with the SSVD results below, which use
the data of [2].

## PEFT

The PEFT examples fine-tune selected linear layers of the pretrained model
using low-rank adaptation variants, while the main pretrained parameters stay
frozen. The backend is selected directly in the YAML configuration via
`adapter_conf.adapter_type`.

### Supported adapter backends

- **LoRA**: https://arxiv.org/abs/2106.09685
- **DoRA**: https://arxiv.org/abs/2402.09353
- **PiSSA**: https://arxiv.org/abs/2404.02948
- **SVFT**: https://arxiv.org/abs/2405.19597
- **SSVD**: https://arxiv.org/abs/2509.02830

Example configurations are provided in `conf/tuning/peft_tuning_owsm_*.yaml`
(`lora`, `dora`, `pissa`, `svft`, `ssvd`). A backend is enabled with:

```yaml
use_adapter: true
adapter: lora
adapter_conf:
    rank: 32
    alpha: 64
    dropout_rate: 0.0
    adapter_type: lora   # or: dora, pissa, svft, ssvd
    target_modules: [attn.linear_q, attn.linear_v]
```

**SSVD rotation map.** `rotation_map: cayley` applies the exact Cayley
transform `(I - S)^{-1}(I + S)`, which is strictly orthogonal.
`rotation_map: linear` (default, the setting used in the paper) evaluates the
Cayley transform via a truncated Neumann series, keeping only the first-order
term `I + 2S`; this introduces a small orthogonality error but is much faster.
Both share the same parameters, so checkpoints are interchangeable.
Experiments on MyST / OWSM v3.1 show the gap between the two mappings is
negligible (see [2], Section V-C, Table VI).

**Checkpoints.** The configs use `save_strategy: all`, which saves the whole
model. `save_strategy: adapter_only` saves only the adapters. Inference then
loads the frozen parameters from the files in `init_param`, so these must stay
in place. The checkpoints of PiSSA, SVFT and SSVD also hold the SVD factors that
the adapters are defined on. For SVFT and SSVD these are as large as the adapted
weights or larger.

**Training again.** To continue with the same adapter, add the trained model to
`init_param`: only the trained model with `all`, or the pretrained model and then
the trained model with `adapter_only`. To start a new adapter on the trained
model, also set `ignore_init_mismatch: true` and use another `adapter_type` or
rank. This needs a model saved with `all`, and it is not possible for DoRA, which
does not merge its adapter into the weight.

# RESULTS

## exp/s2t_train_s2t_raw_bpe50000 (LoRA, data of this recipe without timestamps)

Configuration: `conf/tuning/peft_tuning_owsm_lora.yaml`, 15 epochs, 1 GPU.

`local/data.sh` kept 57,332 (train), 9,159 (dev) and 10,288 (test) utterances.
Without the utterances longer than 30 s, 55,237 (train) and 8,934 (dev) remain.
The test set differs slightly from that of [2], so the error rates here and
those of SSVD below are not strictly comparable.

WER by the length of the utterance. The model is trained on utterances of up to
30 s without timestamps, and `decode_long` cuts longer audio at timestamps. 48
utterances have 20 or more inserted words. 45 of them are longer than 30 s, and
28 repeat the same words (see https://github.com/espnet/espnet/issues/7350).

|Length|Snt|Wrd|Sub|Del|Ins|Err|
|---|---|---|---|---|---|---|
|up to 25 s|9796|158069|8.2|2.6|2.7|13.6|
|25 s to 30 s|222|11794|7.9|2.0|2.8|12.8|
|over 30 s|270|19438|8.5|2.6|17.2|28.3|

## Environments (LoRA)
- date: `Sat Jan  2 07:32:50 JST 2027`
- python version: `3.12.8 | Intel Corporation | (main, Mar 31 2025, 23:28:18) [GCC 14.2.0]`
- espnet2 version: `espnet2 202611`
- pytorch version: `pytorch 2.13.0+cu129`
- Git hash: `eee0d398b290a9fffccd3c459c2cc032c66a9ad9`
  - Commit date: `Thu Dec 31 17:27:29 2026 -0500`

### WER

|dataset|Snt|Wrd|Corr|Sub|Del|Ins|Err|S.Err|
|---|---|---|---|---|---|---|---|---|
|decode_s2t_s2t_model_15epoch/test_filter|10288|189301|89.2|8.2|2.6|4.2|15.0|68.7|

### CER

|dataset|Snt|Wrd|Corr|Sub|Del|Ins|Err|S.Err|
|---|---|---|---|---|---|---|---|---|
|decode_s2t_s2t_model_15epoch/test_filter|10288|949567|95.1|2.0|3.0|5.0|10.0|68.7|

### TER

|dataset|Snt|Wrd|Corr|Sub|Del|Ins|Err|S.Err|
|---|---|---|---|---|---|---|---|---|
|decode_s2t_s2t_model_15epoch/test_filter|10288|689128|93.4|3.4|3.2|4.6|11.2|68.7|

## exp/s2t_peft_tuning_owsm_ssvd (current espnet master)

Configuration: `conf/tuning/peft_tuning_owsm_ssvd.yaml`, 15 epochs, 1 GPU.

## Environments (current espnet master)
- date: `Mon Aug 31 22:24:49 CEST 2026`
- python version: `3.10.21 | packaged by conda-forge`
- espnet version: `espnet 202604`
- pytorch version: `pytorch 2.7.1`

### WER

|dataset|Snt|Wrd|Corr|Sub|Del|Ins|Err|S.Err|
|---|---|---|---|---|---|---|---|---|
|decode_15epoch/test_filter|10328|184823|89.2|7.2|3.6|2.8|13.6|65.9|

### CER

|dataset|Snt|Wrd|Corr|Sub|Del|Ins|Err|S.Err|
|---|---|---|---|---|---|---|---|---|
|decode_15epoch/test_filter|10328|927685|93.9|2.0|4.0|2.9|9.0|65.9|

### TER

|dataset|Snt|Wrd|Corr|Sub|Del|Ins|Err|S.Err|
|---|---|---|---|---|---|---|---|---|
|decode_15epoch/test_filter|10328|673551|92.4|2.9|4.6|2.7|10.3|65.9|

## exp/s2t_peft_tuning_owsm_ssvd (espnet 202503 reference run)

Model: https://huggingface.co/wangpuupup/myst_peft_tuning_owsm_ssvd

## Environments (202503 reference run)
- date: `Wed May  6 00:29:18 EDT 2026`
- python version: `3.10.13 | packaged by conda-forge | (main, Dec 23 2023, 15:36:39) [GCC 12.3.0]`
- espnet version: `espnet 202503`
- pytorch version: `pytorch 2.4.0`
- Git hash: `1efdaa835178b0ce5034904e29f89f8fc7e0a358`
  - Commit date: `Thu May 22 12:09:45 2025 -0400`

### WER

|dataset|Snt|Wrd|Corr|Sub|Del|Ins|Err|S.Err|
|---|---|---|---|---|---|---|---|---|
|decode_15epoch/test_filter|10328|184823|89.2|7.2|3.6|2.9|13.8|65.9|

### CER

|dataset|Snt|Wrd|Corr|Sub|Del|Ins|Err|S.Err|
|---|---|---|---|---|---|---|---|---|
|decode_15epoch/test_filter|10328|927685|93.9|2.0|4.1|3.0|9.2|65.9|

### TER

|dataset|Snt|Wrd|Corr|Sub|Del|Ins|Err|S.Err|
|---|---|---|---|---|---|---|---|---|
|decode_15epoch/test_filter|10328|673551|92.4|2.9|4.7|2.7|10.3|65.9|

# References

[1] Pradhan, Sameer, Ronald Cole, and Wayne Ward. "My Science Tutor (MyST)--a Large Corpus of Children's Conversational Speech." Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024). 2024.

[2] Wang, Pu, Shinji Watanabe, and Hugo Van Hamme. "SSVD: Structured SVD for Parameter-Efficient Fine-Tuning and Benchmarking under Domain Shift in ASR," ASRU 2025, doi: 10.1109/ASRU65441.2025.11434624. https://arxiv.org/abs/2509.02830

[3] Wang, Pu, Shinji Watanabe, and Hugo Van Hamme. "SSVD-O: Parameter-Efficient Fine-Tuning with Structured SVD for Speech Recognition." ICASSP 2026, doi: 10.1109/ICASSP55912.2026.11462142.

[4] Attia, Ahmed Adel, et al. "Kid-Whisper: Towards Bridging the Performance Gap in Automatic Speech Recognition for Children VS. Adults." 2023. https://arxiv.org/abs/2309.07927
