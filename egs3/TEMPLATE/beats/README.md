# ESPnet3 BEATs pre-training template

Shared defaults for BEATs iterative pre-training
([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)) with
`espnet3.systems.beats.system.BeatsSystem`. Real recipes (for example
`egs3/audioset/beats`) keep only overrides in their own `conf/`, and their
`run.py` is the shared launcher:

```python
from espnet3.systems.beats.system import BeatsSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(BeatsSystem)
```

## Pipeline

One `run.py` invocation trains one BEATs iteration, selected by
`iteration` in the training config. `pretrain` runs the first five stages
below in order on a single device; the defaults (`--stages all`) are
`pretrain measure pack_model upload_model`. `pretrain` cannot be combined with
the stages it runs.

The config column lists the roles a stage needs, each passed as
`--<role>_config`. A role is checked before its stage runs, so
`--train_tokenizer_config` is also passed at iteration 0, where
`train_tokenizer` does nothing.

| Stage | Config roles | Iteration 0 | Iteration N > 0 |
|---|---|---|---|
| `create_dataset` | `training` | Build the recipe manifests | (already built) |
| `train_tokenizer` | `train_tokenizer`, `training` | No-op | Distill a VQ tokenizer from `teacher_ckpt_path`; export `beats_tokenizer_iter<N>.pt` |
| `infer` | `inference`, `training` | Random-projection tokenization | Tokenize with `beats_tokenizer_iter<N>.pt` (also needs `train_tokenizer` to locate it, unless `model.tokenizer_ckpt_path` is set) |
| `collect_stats` | `training` | Write `feats_shape` | (reuse, stats are iteration-invariant) |
| `train` | `training` | Train the encoder; export `beats_encoder_iter<N>.pt` | Same |
| `pretrain` | `training`, `inference`, `train_tokenizer` | The five stages above | Same |
| `measure` | `metrics` | Codebook usage of the targets (`CodebookUsage`) | Same |
| `pack_model` | `training`, `publication` | Bundle the exported encoder | Bundle the encoder and `beats_tokenizer_iter<N>.pt` (also needs `train_tokenizer` to locate it, unless `model.tokenizer_ckpt_path` is set) |
| `upload_model` | `publication` | Upload the bundle | Same |

The `.pt` exports are written by the `BeatsCheckpointExport` callback
(`trainer.callbacks` in both training configs) when training ends, from the
top-K checkpoints of that run.

Outputs of iteration `N` with `ssl_tag: base`:

```
exp/stats_base/{train,valid}/feats_shape
exp/beats_iter<N>_base/targets/{train,valid}/{target.scp,target_shape}
exp/beats_iter<N>_base/beats_encoder_iter<N>.pt
exp/beats_tokenizer_iter<N>_base/beats_tokenizer_iter<N>.pt   # N > 0
```

## Quick start

```bash
# Iteration 0
python run.py --stages pretrain measure \
    --training_config conf/training.yaml \
    --train_tokenizer_config conf/train_tokenizer.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml

# Iteration 1 (`training_iter1.yaml` sets `iteration: 1` and
# `teacher_ckpt_path` to the iteration-0 encoder)
python run.py --stages pretrain measure \
    --training_config conf/training_iter1.yaml \
    --train_tokenizer_config conf/train_tokenizer.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
```

Multi-GPU training runs every stage of the invocation in each rank, so
`pretrain` refuses `num_device * num_nodes > 1`. Run `create_dataset`,
`train_tokenizer`, `infer`, `collect_stats`, and `train` as separate `run.py`
invocations instead (see `egs3/audioset/beats/README.md`).

## Notes for recipe authors

- `fbank_mean`, `fbank_std`, `waveform_input`, `iteration`, and
  `teacher_ckpt_path` are set once in the training config; `BeatsSystem` copies
  them into the tokenizer training and inference configs, where they are `???`.
- Recipe datasets inherit `BaseDataset` and declare `speech` as `audio`
  (16 kHz mono waveform, `waveform_input: true`) or as `fbank`
  (`(num_frames, 128)` features, `waveform_input: false`), plus `target` as
  `text` when they read a `target.scp`. The `fbank` kind is registered by
  `espnet3.systems.beats.src.kinds`; import that module in the dataset module.
- `conf/inference.yaml` declares the waveform contract. For
  `waveform_input: false`, `BeatsSystem` declares `speech` as `fbank` instead,
  so a recipe does not repeat the input mode in its inference config.
- The TEMPLATE values are the BEATs base model (paper Table 4) with a 400K-step
  budget (`trainer.max_steps`). Recipes that count in epochs of their corpus
  (e.g. AudioSet-2M: 56 encoder / 14 tokenizer epochs) set `max_epochs` and
  `max_steps: -1`.
- `dataset.test[*].name` in `inference.yaml` must match the target directories
  read by the training config (`${target_dir}/<name>/target.scp`), and each
  entry must select the same items in the same order as the corresponding
  training entry, because targets are keyed by dataset index.
- `batch_bins` is per device. ESPnet2 splits a batch across GPUs, so an egs2
  `batch_bins` on N GPUs corresponds to `batch_bins / N` here.
