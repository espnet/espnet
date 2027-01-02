# OWSM v4 clean S2T recipe

This egs3 recipe trains **OWSM v4** from the raw licence-free corpora. It needs
no `egs2/owsm_v4/s2t1/local/` preparation and no published dump at runtime:
the egs2 prep scripts are the specification, and the published dump is used
only as an offline test oracle.

## Data Preparation

One corpus is wired up so far, in its own directory under
`dataset/sub_datasets/`:

| corpus | splits | source |
|---|---|---|
| LibriSpeech | `train` (train-clean-100, train-clean-360, train-other-500), `dev` (dev-clean, dev-other) | OpenSLR 12, flac release plus `original-mp3` |

LibriSpeech needs **both** releases. The flac release only says which speakers
are in which split; the chapter audio and the sentence offsets OWSM cuts its
spans at are in the separate `original-mp3` release, and every chapter of a
split's speakers is taken from it.

`LIBRISPEECH` is read as `${oc.env:LIBRISPEECH,${recipe_dir}/download/librispeech}`,
so **unset means "download it here", not "fail"**: `prepare_source` fetches
both releases from OpenSLR (about 140 GiB). `LIBRISPEECH_MP3` is only needed
when the two releases are kept in separate trees.

Each split is built once and served from
`<OWSM_CACHE>/librispeech/hf_audio_index/<split>/`, written to a temporary
directory and renamed into place, so an interrupted build leaves no partial
index. `OWSM_CACHE` defaults to `<recipe>/data/hf`. Rows whose audio is
missing are skipped and logged to `<split>.failures.jsonl` rather than
aborting the build.

### What one utterance looks like

OWSM packs short segments into spans of at most 30 s and conditions each span on
the previous one. A cached row carries the pieces, and `BaseOWSMDataset` composes
the prefix on read:

```
utt_id    LibriSpeech_116_288045_000083490_000094140_en_asr
wav_path  <corpus>/mp3/116/288045/288045.mp3
start/end 83.49 .. 94.14
lang/task en / asr          tgt_lang  (empty for ASR, e.g. "de" for translation)
text      <0.00> <first sentence><t1><t2> <second sentence><t3> ...
text_prev <na>, or the previous span's text   text_ctc  the span's words, no tags
```

**The id and the text spell the language differently, and that is not a bug.**
The id keeps the two-letter code, because `merge_short_utterances` mints it
before `egs2/owsm_v3/s2t1/local/filter_lang_id.py` rewrites the *text* prefix
to ISO 639-3 (`<eng>`, `<st_deu>`). Anything deriving both from one field
produces ids that do not match the published data.

`text` is stored **without** the `lang`+`task` prefix, so the ISO scheme can
change without rebuilding the cache and `lang`/`task` stay filterable.

### Adding a corpus

A new corpus is a directory under `dataset/sub_datasets/` plus its entries in
each training config: `create_dataset.corpora`, `dataset.train`/`valid` and
`tokenizer.text_builder.entries`. Append to `dataset.train`, never reorder it,
or every shape key after the change is invalidated. The shared layer carries
the rest:

- `dataset/utterances.py`: the egs2 utterance layer (`merge_short_utterances`,
  `generate_long_utterances`).
- `dataset/utils.py`: the symbol and ISO tables, `list_nlsyms()` and the cache
  schema.
- `dataset/builder.py`: `BaseOWSMBuilder`, with source resolution, split selection,
  atomic writes and per-file failure logging.
- `dataset/dataset.py`: `BaseOWSMDataset`, which loads a split, composes the
  prefix and reads the audio span.

A corpus whose licence allows it can download its archives in
`prepare_source` with `espnet3.utils.download_utils.download_url(...,
resume=True)`, as the LibriSpeech builder does.

A sub-dataset overrides `iter_rows()` and `is_valid_source_root()` and sets its
`config.yaml`; its `dataset.py` only names the class.

## Commands

Run the following commands from `egs3/owsm_v4_clean/esp2_s2t/`. Set
`train_config` to one of the three model sizes listed under
[Configs](#configs).

```bash
export LIBRISPEECH=/path/to/librispeech   # unset: downloaded under download/
export OWSM_CACHE=/scratch/owsm_cache     # unset: <recipe>/data/hf
. ./path.sh
train_config=conf/training_base.yaml

python run.py --stages create_dataset --training_config $train_config
python run.py --stages train_tokenizer collect_stats --training_config $train_config
python run.py --stages train --training_config $train_config
python run.py --stages infer measure --training_config $train_config \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
```

The three sizes share the data and the tokenizer, so run `create_dataset` and
`train_tokenizer` once. Each size has its own `collect_stats` output.

`train` runs `train_tokenizer` by itself when the tokenizer is missing. It
does **not** run `collect_stats`, and the model normalises with `global_mvn`
from `${stats_dir}/train/feats_stats.npz`, so that stage is not optional.

### Configs

`conf/training_{base,small,medium}.yaml` are the three OWSM v4 model sizes
(about 102M, 370M and 1.02B parameters). They share the same corpora, so
`create_dataset`, `dataset.train`/`valid` and `tokenizer.text_builder` are the
same in all three.

`run.py` merges each over the `egs3/TEMPLATE/esp2_s2t` defaults through
`load_and_merge_config`. A script that reads a training config should use the
same helper rather than `OmegaConf.load`:

    from espnet3.utils.config_utils import load_and_merge_config
    cfg = load_and_merge_config(Path("conf/training_base.yaml"),
                                config_name="training.yaml")

### Training

Three settings move together and are the easiest thing to get wrong:

    batch_size x ranks x accumulate_grad_batches = 320
    limit_train_batches = 10,000 x accumulate_grad_batches

320 is egs2's global batch, and 10,000 is its `num_iters_per_epoch`, but that
counts **optimizer** steps where Lightning counts micro-batches, hence the
second line. `batch_size` is **per rank**, unlike espnet2 where it is the
global total. To change the GPU count, scale `accumulate_grad_batches` and
`limit_train_batches` and leave `batch_size` alone, or the warmup schedule
spans a different number of epochs than egs2's.

**Batching is a flat `batch_size` on a plain torch DataLoader**, as
`egs2/owsm_v4/s2t1` uses, not an espnet2 sampler, so `shuffle: true` draws
across the whole mixture. A `numel` sampler would sort on `feats_shape`, which
is constant because `S2TPreprocessor` pads all speech to one 30 s window, so
batches would come out in cache order. `multiprocessing_context: spawn` is
required: forked workers die with "CUDA error: initialization error", and since
the loaders are rebuilt every epoch, that can first show at epoch 2.

A checkpoint is written every 1,000 steps and `fit.ckpt_path: last` resumes
from it, so a job that hits its walltime mid-epoch is resumed by rerunning the
same command.

### Tokenizer

One shared SentencePiece **unigram** vocabulary of 50,000 pieces, as the
published v4 model uses (`s2t.sh` defaults `bpemode=unigram`). The 1,681
special symbols are passed as `user_defined_symbols` so they survive as single
pieces:

```
<eng><asr><0.00> the quick brown fox<2.50>
  -> ['▁', '<eng>', '<asr>', '<0.00>', '▁the', '▁quick', '▁brown', '▁fo', 'x', '<2.50>']
```

The text is gathered by streaming the built cache. `tokenizer.sample_size`
(reservoir-sampled, seeded) bounds what is written as more corpora join, and
`train_extremely_large_corpus` lets the unigram trainer handle a corpus past
2^31 characters. Run it **after** `create_dataset` and **before**
`collect_stats`: the gather reads the cache, and the preprocessor needs
`tokens.txt` before it can turn `text` into `text_shape`.

`list_nlsyms()` returns the **full** published v4 inventory of 1,681 symbols: `<na>`,
`<nospeech>`, 151 languages, `<asr>`, 25 translation directions and 1,502
timestamps, not just what the wired-up corpora emit. A vocabulary sized to
today's corpora would have to be rebuilt, and every model retrained, the first
time a corpus arrived with a language it had never seen. A test checks the
inventory against `espnet/owsm_v4_medium_1B`'s `bpe.model`.

### Decoding and scoring

`conf/inference.yaml` decodes with the long-form backend in
`espnet3/systems/esp2_s2t/src/longform/`, which returns the joined text as
`hyp` and one entry per utterance as `segments`. The `infer` stage writes only
`hyp`; `segments` reaches `InferenceModel` and the demo. The language and task
come from each reference's own tags through
`espnet3.systems.esp2_s2t.src.prompts.PromptFromTags`.

`predict_time: false` decodes a recording that fits in one 30 s window without
timestamps, as one segment. With timestamps, the beams that lose go on
transcribing the padding after the speech until the maximum length, which
made 16 LibriSpeech test-clean utterances decode about 10x slower, to the
same text. A longer recording is still cut into windows by its timestamps.

`conf/metrics.yaml` reports **CER, WER and TER**, which is what
`egs2/TEMPLATE/s2t1/s2t.sh` reports, using
`espnet3/systems/esp2_s2t/metrics/error_rate.py`. `TER` is an error rate over
the model's own SentencePiece pieces, *not* sacreBLEU's translation edit rate.
Tags are removed from both sides using the recipe's `nlsyms`, and there is no
text cleaner by default. Scoring uses jiwer rather than sclite, so expect small
differences from published numbers.

### Published checkpoint

`conf/inference_pretrained_<size>.yaml` and `conf/metrics_pretrained.yaml`
score the published OWSM v4 checkpoints on the standard LibriSpeech test-clean
and test-other, loading them through `Speech2Text.from_pretrained`:

| size | checkpoint |
| --- | --- |
| `base` | [`espnet/owsm_v4_base_102M`](https://huggingface.co/espnet/owsm_v4_base_102M) |
| `small` | [`espnet/owsm_v4_small_370M`](https://huggingface.co/espnet/owsm_v4_small_370M) |
| `medium` | [`espnet/owsm_v4_medium_1B`](https://huggingface.co/espnet/owsm_v4_medium_1B) |

The test sets are read straight from `$LIBRISPEECH` with the
`librispeech_100` recipe's reader, so `create_dataset` is not needed.
`conf/training_<size>.yaml` only supplies the experiment directory; it did not
train the checkpoint. For example, for `medium`:

```bash
python run.py --stages infer measure \
    --training_config conf/training_medium.yaml \
    --inference_config conf/inference_pretrained_medium.yaml \
    --metrics_config conf/metrics_pretrained.yaml
```

The models write cased, punctuated text, so both sides go through Whisper's
English normalizer before scoring. TER counts the checkpoints' own
SentencePiece pieces; the three sizes share one `bpe.model`. Output goes to
`exp/owsm_v4_clean_<size>/inference_pretrained/`.

`conf/publication_pretrained_<size>.yaml` packs the same checkpoint as an
ESPnet3 model without its weights: the packed inference config downloads them
from the checkpoint's repository when the model is built, so the bundle holds
only configs.

```bash
python run.py --stages pack_model \
    --training_config conf/training_medium.yaml \
    --inference_config conf/inference_pretrained_medium.yaml \
    --metrics_config conf/metrics_pretrained.yaml \
    --publication_config conf/publication_pretrained_medium.yaml
```

The bundle is written to `exp/owsm_v4_clean_<size>/model_pack_pretrained/`,
with the results of `measure`, so run `infer measure` first.

### Parallelism

espnet3's parallel stages, such as `collect_stats`, run on the `parallel`
block, chosen by environment because the right answer differs by stage:

```yaml
parallel:
  env: ${oc.env:OWSM_PARALLEL_ENV,local}
  n_workers: ${oc.decode:${oc.env:OWSM_PARALLEL_WORKERS,1}}
  options: {}
```

The default is one local process; export `OWSM_PARALLEL_WORKERS=128` to use a
whole CPU node. For `collect_stats` over a large mixture, export
`OWSM_PARALLEL_ENV=slurm` and `OWSM_PARALLEL_WORKERS=64`, and the work fans
out as a dask-jobqueue cluster, one Slurm job per worker. The account, partition and walltime are
machine-local, so they come from the dask config that `DASK_CONFIG` points at,
not from the recipe:

```yaml
jobqueue:
  slurm:
    account: <your account>
    queue: <your partition>
    cores: 8
    processes: 1
    memory: 30GB
    walltime: "08:00:00"
```

## Results

### Base

- Training config: `conf/training_base.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`

No results or pretrained model yet.

### Small

- Training config: `conf/training_small.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`

No results or pretrained model yet.

### Medium

- Training config: `conf/training_medium.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`

No results or pretrained model yet.

### Published OWSM v4 base

- Training config: `conf/training_base.yaml` (experiment directory only)
- Inference config: `conf/inference_pretrained_base.yaml`
- Metrics config: `conf/metrics_pretrained.yaml`
- Publication config: `conf/publication_pretrained_base.yaml`

This is the published OWSM v4 checkpoint, trained with `egs2/owsm_v4` on the
full OWSM v4 data, not a model trained by this recipe. Its ESPnet3 package
will be replaced by a model trained with this recipe once one is available.

Decoded with beam size 5, no CTC and no timestamps; written to
`exp/owsm_v4_clean_base/inference_pretrained/<test set>/`. See
[Published checkpoint](#published-checkpoint) for the commands.

| dataset | WER | CER | TER |
| --- | --- | --- | --- |
| test-clean | 3.80 | 1.45 | 4.75 |
| test-other | 8.96 | 3.96 | 11.03 |

#### Pretrained model

- [`espnet/owsm_v4_base_102M`](https://huggingface.co/espnet/owsm_v4_base_102M)

### Published OWSM v4 small

- Training config: `conf/training_small.yaml` (experiment directory only)
- Inference config: `conf/inference_pretrained_small.yaml`
- Metrics config: `conf/metrics_pretrained.yaml`
- Publication config: `conf/publication_pretrained_small.yaml`

This is the published OWSM v4 checkpoint, trained with `egs2/owsm_v4` on the
full OWSM v4 data, not a model trained by this recipe. Its ESPnet3 package
will be replaced by a model trained with this recipe once one is available.

Decoded with beam size 5, no CTC and no timestamps; written to
`exp/owsm_v4_clean_small/inference_pretrained/<test set>/`. See
[Published checkpoint](#published-checkpoint) for the commands.

| dataset | WER | CER | TER |
| --- | --- | --- | --- |
| test-clean | 2.50 | 0.93 | 3.22 |
| test-other | 5.73 | 2.40 | 7.20 |

#### Pretrained model

- [`espnet/owsm_v4_small_370M`](https://huggingface.co/espnet/owsm_v4_small_370M)

### Published OWSM v4 medium

- Training config: `conf/training_medium.yaml` (experiment directory only)
- Inference config: `conf/inference_pretrained_medium.yaml`
- Metrics config: `conf/metrics_pretrained.yaml`
- Publication config: `conf/publication_pretrained_medium.yaml`

This is the published OWSM v4 checkpoint, trained with `egs2/owsm_v4` on the
full OWSM v4 data, not a model trained by this recipe. Its ESPnet3 package
will be replaced by a model trained with this recipe once one is available.

Decoded with beam size 5, no CTC and no timestamps; written to
`exp/owsm_v4_clean_medium/inference_pretrained/<test set>/`. See
[Published checkpoint](#published-checkpoint) for the commands.

| dataset | WER | CER | TER |
| --- | --- | --- | --- |
| test-clean | 2.16 | 0.81 | 2.72 |
| test-other | 4.38 | 1.82 | 5.57 |

#### Pretrained model

- [`espnet/owsm_v4_medium_1B`](https://huggingface.co/espnet/owsm_v4_medium_1B)
