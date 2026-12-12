# mini_an4 esp2_beats recipe

A CI fixture for the ESPnet3 BEATs pre-training stages, not a
result-producing recipe. It runs two BEATs iterations of a tiny model on a
handful of AN4 utterances. For a recipe intended to produce results, see
[AudioSet](../../audioset/esp2_beats/README.md).

## Data Preparation

The recipe reads the bundled AN4 archive `downloads.tar.gz`, a link to
`../esp2_asr/downloads.tar.gz`. `create_dataset` extracts it and builds the
manifests under `data/` (it needs `sph2pipe` on `PATH`). Only the audio is
used; the transcripts are ignored. The training targets are written by the
`infer` stage.

## Commands

Run from this directory. The commands exercise dataset preparation,
tokenization, statistics collection, tokenizer and encoder training,
measurement, and packing:

```bash
source path.sh

# Iteration 0: random-projection targets -> encoder, codebook usage, bundle
python run.py \
  --stages create_dataset infer collect_stats train measure pack_model \
  --training_config conf/training.yaml \
  --inference_config conf/inference.yaml \
  --metrics_config conf/metrics.yaml \
  --publication_config conf/publication.yaml

# Iteration 1: tokenizer distilled from the iteration-0 encoder -> targets ->
# encoder, codebook usage, bundle with that tokenizer
python run.py \
  --stages train_tokenizer infer train measure pack_model \
  --training_config conf/training_iter1.yaml \
  --train_tokenizer_config conf/train_tokenizer.yaml \
  --inference_config conf/inference.yaml \
  --metrics_config conf/metrics.yaml \
  --publication_config conf/publication.yaml
```

Several stages share one invocation here because the fixture runs on a single
CPU device. This one-epoch, two-batch model checks that the pipeline runs; the
codebook usage numbers are not meaningful, and no pretrained model is
provided.
