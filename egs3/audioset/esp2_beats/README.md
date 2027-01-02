# audioset esp2_beats recipe

ESPnet3 port of [`egs2/audioset/ssl1`](../../../egs2/audioset/ssl1): iterative
[BEATs](https://arxiv.org/abs/2212.09058) pre-training of a Transformer audio
encoder together with a VQ acoustic tokenizer on AudioSet-2M, following the
paper's Table 4 setup. Stages are implemented by
`espnet3.systems.esp2_beats.system.ESP2BeatsSystem`; the shared defaults and
the stage reference are in
[`egs3/TEMPLATE/esp2_beats`](../../TEMPLATE/esp2_beats/README.md).

## Data Preparation

This recipe does not download AudioSet: the audio is YouTube content that
cannot be redistributed. Obtain it yourself and arrange it as follows.

1. Download the three segment lists from the
   [AudioSet download page](https://research.google.com/audioset/download.html):
   `eval_segments.csv`, `balanced_train_segments.csv`, and
   `unbalanced_train_segments.csv`.
2. Download the 10-second clip of every row (YouTube id, start, end) with a
   downloader of your choice and save it as 16 kHz mono `<YTID>.wav`.
3. Put the lists and the clips under one root:

   ```
   <AudioSet root>/
     eval_segments.csv
     balanced_train_segments.csv
     unbalanced_train_segments.csv
     eval_wav/<YTID>.wav
     balance_wav/<YTID>.wav
     unbalanced_wav/<YTID>.wav
   ```

4. Set `AUDIOSET` to that root, or `create_dataset.source_dir` in
   `conf/training.yaml`.

`create_dataset` then writes `data/manifest/{train,eval}.tsv`. Rows whose clip
is missing are skipped and counted in the log, so a partial download works.
Clips of segments shorter than 10 seconds are cut to the segment length, and
clips outside 0.1-11 seconds are dropped, as in egs2. The ~2M clips are
inspected with the workers of `create_dataset.parallel` (16 local workers by
default). The names above are set in
[`dataset/config.yaml`](dataset/config.yaml).

Existing egs2 fbank dumps can be used instead of waveforms with
`data_src_args.feats_path: <egs2>/dump/fbank/<split>/feats.scp` (in the
training, tokenizer training, and inference configs) and
`waveform_input: false` in the training config. The dataset then declares
`speech` as `fbank` instead of `audio`, and so does the inference contract.

## Commands

Run from `egs3/audioset/esp2_beats/`. The recipe trains on 2 GPUs
(`num_device: 2`), and Lightning re-runs the stages of an invocation in every
rank, so each stage is its own invocation. We recommend installing
[Flash Attention](https://github.com/Dao-AILab/flash-attention) and training
on Ampere-or-newer GPUs (`bf16-mixed`).

```bash
. ./path.sh
export AUDIOSET=/path/to/audioset

# Iteration 0: manifests, random-projection targets, shape statistics
python run.py --stages create_dataset --training_config conf/training.yaml
python run.py --stages infer \
    --training_config conf/training.yaml --inference_config conf/inference.yaml
python run.py --stages collect_stats --training_config conf/training.yaml
# Iteration 0: encoder (writes exp/beats_iter0_base_as2m/beats_encoder_iter0.pt)
python run.py --stages train --training_config conf/training.yaml

# Iteration 1: tokenizer distilled from the iteration-0 encoder
python run.py --stages train_tokenizer \
    --training_config conf/training_iter1.yaml \
    --train_tokenizer_config conf/train_tokenizer.yaml
# Iteration 1: tokenize with it, then train the encoder again
python run.py --stages infer \
    --training_config conf/training_iter1.yaml \
    --train_tokenizer_config conf/train_tokenizer.yaml \
    --inference_config conf/inference.yaml
python run.py --stages train --training_config conf/training_iter1.yaml

# Any iteration: codebook usage of its targets, then the model bundle
python run.py --stages measure \
    --training_config conf/training_iter1.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
python run.py --stages pack_model upload_model \
    --training_config conf/training_iter1.yaml \
    --train_tokenizer_config conf/train_tokenizer.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml \
    --publication_config conf/publication.yaml
```

`measure` reports how the tokenizer uses its codebook on the eval targets
(`CodebookUsage`: usage, entropy, perplexity), which catches a collapsed
tokenizer before the encoder is trained on it. `pack_model` bundles the
exported encoder, the tokenizer of that iteration (at iteration N > 0; this is
what `--train_tokenizer_config` is for), the configs, and those numbers;
Lightning checkpoints and targets are left out.

The exported `beats_encoder_iter<N>.pt` loads directly into the downstream
classification recipes (`egs2/esc50/asr1`, `egs2/as20k/cls1`) via
`beats_ckpt_path`. `BeatsEncoder` does not read fbank statistics from the
checkpoint, so also set the pre-training statistics in the downstream
`encoder_conf` (not inside `beats_config`):

```yaml
encoder_conf:
    beats_ckpt_path: /path/to/beats_encoder_iter1.pt
    fbank_mean: 15.66439
    fbank_std: 6.38312
```

### Mapping from egs2/audioset/ssl1

| egs2 | ESPnet3 |
|---|---|
| stages 1-3: `local/data.sh`, format, `--max_wav_duration 11` | `create_dataset` (`dataset/builder.py`) |
| stage 4: fbank dump + corpus stats | fbank computed on the fly from waveforms (`waveform_input: true`); `fbank_mean`/`fbank_std` in `conf/training.yaml` |
| stage 5: `audio_tokenization.sh` (`beats_random` / `beats`) | `infer` (`BeatsTokenizationModel`) |
| stage 6: collect stats | `collect_stats` |
| stage 7: `train_tokenizer`, `tokenizer_inference`, `train_encoder`, `generate_checkpoint` | `train_tokenizer`, `infer`, `train`; `generate_checkpoint` is the `BeatsCheckpointExport` callback at the end of training |
| (HF upload, manual) | `measure`, `pack_model`, `upload_model` |
| `conf/beats_base.yaml` + `conf/ds_beats.json` | `conf/training.yaml` (+ TEMPLATE defaults) |
| `conf/tok_beats_base.yaml` + `conf/ds_beats_tok.json` | `conf/train_tokenizer.yaml` (+ TEMPLATE defaults) |
| `conf/as2m_inf.yaml` | `conf/inference.yaml` (+ TEMPLATE defaults) |

Differences from the egs2 recipe:

- `batch_bins` is per device in ESPnet3 (ESPnet2 splits each batch across GPUs),
  so egs2's `batch_bins: 420000` on 2 GPUs is `210000` per device here.
- DeepSpeed (ZeRO stage 0, bf16) is replaced by Lightning DDP with
  `bf16-mixed`; `WarmupDecayLR` by the equivalent `PiecewiseLinearWarmupLR`.
- `fbank_mean`/`fbank_std` are set once in `conf/training.yaml` and passed as
  `encoder_conf` arguments to the encoder, the tokenizer, the tokenizer's
  teacher, and tokenization alike. In egs2, stage 4 writes the corpus
  statistics into the configs correctly, but in the encoder and tokenizer
  configs they sit inside `beats_config`/`tokenizer_config`. `BeatsEncoder`
  only takes them as constructor arguments, so those values are stored but
  never used: encoder and tokenizer training (and checkpoints loaded as a
  teacher) normalized with the library defaults (15.29130/5.90532). Only
  iteration-0 tokenization, whose `conf/as2m_inf.yaml` has the values at the
  top level, used the AudioSet statistics. The released egs2 checkpoints were
  therefore trained with the defaults, which is also what downstream recipes
  use when `fbank_mean`/`fbank_std` are not set.

## Results

### BEATs base, iteration 0

- Training config: `conf/training.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`

Results are not available yet: the full AudioSet-2M pre-training with this
recipe is in progress.

The egs2 recipe that this one ports reached 29.72 AS-20K test mAP and 93.35
ESC-50 5-fold accuracy with its iteration-0 encoder. Those numbers were
produced by `egs2/audioset/ssl1`, not by this recipe, and the two differ in
fbank normalization (see the mapping above).

#### Pretrained model

- None from this recipe yet. From the egs2 recipe:
  [`jaeyeonkim99/BEATs-base-AS2M-iter0`](https://huggingface.co/jaeyeonkim99/BEATs-base-AS2M-iter0)

### BEATs base, iteration 1

- Training config: `conf/training_iter1.yaml`
- Tokenizer training config: `conf/train_tokenizer.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`

Results are not available yet, for the same reason.

The egs2 recipe reached 31.26 AS-20K test mAP and 93.35 ESC-50 5-fold accuracy
with its iteration-1 encoder.

#### Pretrained model

- None from this recipe yet. From the egs2 recipe:
  [`jaeyeonkim99/BEATs-base-AS2M-iter1`](https://huggingface.co/jaeyeonkim99/BEATs-base-AS2M-iter1)
  (encoder) and
  [`jaeyeonkim99/BEATs-tokenizer-AS2M-iter1`](https://huggingface.co/jaeyeonkim99/BEATs-tokenizer-AS2M-iter1)
  (tokenizer)

### References

```bibtex
@inproceedings{chen2022beats,
  title={BEATs: Audio Pre-Training with Acoustic Tokenizers},
  author={Chen, Sanyuan and Wu, Yu and Wang, Chengyi and Liu, Shujie and
          Tompkins, Daniel and Chen, Zhuo and Wei, Furu},
  booktitle={ICML},
  year={2023}
}

@inproceedings{bharadwaj2025openbeats,
  title={OpenBEATs: A Fully Open-Source General-Purpose Audio Encoder},
  author={Bharadwaj, Shikhar and Cornell, Samuele and Choi, Kwanghee and
          Fukayama, Satoru and Shim, Hye-jin and Deshmukh, Soham and Watanabe, Shinji},
  booktitle={WASPAA},
  year={2025}
}
```
