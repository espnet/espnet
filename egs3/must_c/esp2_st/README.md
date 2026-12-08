# MuST-C speech translation recipe

## Data Preparation

Run `create_dataset` to build the Hugging Face (HF) cache from the raw
**MuST-C v1** release before using the Dataset. The builder reads the corpus
directly, so you can skip the Kaldi data preparation script
(`egs2/must_c/st1/local/data.sh`).

- Language pair: **en-de** (English speech, German translation), matching
  `src_lang`/`tgt_lang` in `egs2/must_c/st1/run.sh`. It is the builder's
  default (`dataset/config.yaml`) and is named explicitly in
  `conf/tuning/training_st_conformer.yaml`. One cache holds one pair; pass
  `tgt_lang` to read another, and point `cache.cache_dir` at that pair's
  cache.
- Corpus version: **v1** (`MUSTC_v1.0_en-de.tar.gz` from
  https://mt.fbk.eu/must-c-release-v1-0/), matching the `"v1"` argument
  `egs2/must_c/st1/local/data.sh` passes to `local/data_prep.sh`.
- Expected on-disk layout (unpacked corpus root, containing the `en-de/`
  language-pair directory):

  ```
  <corpus_root>/en-de/data/<split>/txt/<split>.yaml   # duration/offset/speaker_id/wav per segment
  <corpus_root>/en-de/data/<split>/txt/<split>.en     # English transcript, one line per segment
  <corpus_root>/en-de/data/<split>/txt/<split>.de     # German translation, one line per segment
  <corpus_root>/en-de/data/<split>/wav/<talk>.wav     # per-talk audio, sliced by offset/duration
  ```

  where `<split>` is one of `train`, `dev`, `tst-COMMON`, `tst-HE`.

- Source root resolution order: an explicit `source_dir=` argument, then the
  `MUST_C` environment variable, then `download/` inside the recipe
  (`builder.dataset_path` in `dataset/config.yaml`), then `data/`. MuST-C
  cannot be fetched non-interactively — the release is behind a licence form
  at https://mt.fbk.eu/must-c-release-v1-0/ — so unpack it yourself into
  `download/`, or point `MUST_C` at wherever it already lives:

  ```bash
  ln -s /path/to/must-c_v1.2 download        # or: export MUST_C=/path/to/must-c_v1.2
  ```

- Logical `test` maps to the physical `tst-COMMON` split (`split_aliases`),
  matching the egs2 recipe's convention. `tst-HE` is available as its own
  split (`"tst-HE"`).

- Each example returns three keys: `speech` (float32 waveform, native MuST-C
  sample rate), `text` (the target text selected by `task`, default `"st"` →
  target-language translation; `task="asr"` → English transcript), and
  `src_text` (English). Passing `inference=True` adds `utt_id`, which
  `conf/inference.yaml` does for its test entries.

  Training cannot carry `utt_id`: `CommonCollateFn` pads and stacks every value
  in the sample dict, so a `str` raises `AttributeError: 'str' object has no
  attribute 'dtype'` on the first batch of train and of `collect_stats` alike.
  Inference reads samples one at a time without collating, and requires an
  identifier (`InferenceRunner.idx_key` defaults to `utt_id`).

- **Case conventions from `run.sh` ARE reproduced**, because they change which
  characters exist at all: `src_case="lc.rm"` (lowercased, punctuation
  stripped, apostrophes kept) and `tgt_case="tc"` (truecase). What is *not*
  reproduced from egs2 is Moses `normalize-punctuation.perl` /
  `tokenizer.perl`; SentencePiece is trained on the cased-but-untokenized text
  and does its own segmentation.

- **Long/short filtering** reproduces `st.sh` stage 4: train and dev keep only
  segments strictly between 0.1 s and 20 s, test sets are left whole. Bounds and
  the split list live under `filter:` in `dataset/config.yaml`; the logic is
  `keep_duration()` / `kept_indices()` in `dataset/builder.py`. Counts:

  | split | as released | after filter |
  |---|---|---|
  | train | 229,703 | **220,466** |
  | dev | 1,423 | **1,381** |
  | test (tst-COMMON) | 2,641 | 2,641 |
  | tst-HE | 600 | 600 |

  The HF cache stays unfiltered — it is the analogue of st.sh's
  `dump/raw/org/<dset>`, and the Dataset applies the bounds when reading it, so
  changing them needs no cache rebuild. Pass `apply_filter=False` to see the
  corpus as released. The SentencePiece text is deliberately **not** filtered:
  `egs2/must_c/st1/run.sh:48-49` overrides `src_bpe_train_text`/
  `tgt_bpe_train_text` to the unfiltered `data/${train_set}/` rather than
  letting `st.sh` default them to the filtered dump, so egs2 builds its
  vocabularies over all 229,703 utterances while training on 220,466.

- Scope: this module reproduces the **egs2 ST recipe** (`egs2/must_c/st1`).

### Dataset usage

```python
from egs3.must_c.esp2_st.dataset import Dataset, DatasetBuilder

# The Dataset only reads the HF cache; it raises if the cache is missing,
# directing you to build it first, as below (`--stages create_dataset` does
# the same build).
cache = {"enabled": True, "backend": "hf", "cache_dir": "data/hf/en_de"}

builder = DatasetBuilder()
if not builder.is_built(recipe_dir=".", cache=cache):
    builder.build(recipe_dir=".", cache=cache, tgt_lang="de")

# tgt_lang="de" reproduces egs2 and is the builder default, so it may be
# omitted; it is spelled out because the pair decides which cache is written.
#
# Lengths are post-filter: the cache holds the corpus as released (229,703
# train segments) and the Dataset drops the ones st.sh stage 4 would.
train = Dataset(split="train", recipe_dir=".", cache=cache, tgt_lang="de")  # 220,466
test = Dataset(split="test", recipe_dir=".", cache=cache, tgt_lang="de")    # 2,641,
                                                            # aliased to tst-COMMON
```

## Commands

### Conformer ST

Run these commands from `egs3/must_c/esp2_st/` after preparing the corpus:

```bash
. ./path.sh
python run.py --stages create_dataset train_tokenizer collect_stats \
    --training_config conf/tuning/training_st_conformer.yaml

python run.py --stages train \
    --training_config conf/tuning/training_st_conformer.yaml

python run.py --stages infer measure \
    --training_config conf/tuning/training_st_conformer.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
```

## Results

### Conformer ST

- Training config: `conf/tuning/training_st_conformer.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`

MuST-C en-de, conformer ST (`conf/tuning/training_st_conformer.yaml`), trained on
the **v1** release (`dataset/config.yaml: version: v1`), decoded with
`conf/inference.yaml` (beam 10) and scored with `conf/metrics.yaml`
(sacreBLEU, `tok:13a`). This is both passes `st.sh` runs: case-sensitive, and
case-insensitive after `remove_punctuation.pl` (suffix `_lc`). All twelve
numbers were checked against the egs2 shell pipeline itself and match exactly.

Converged model: `valid.acc.ave_10best`, the average of the ten best-`valid.acc`
checkpoints (epochs 53-74) after the full 80 epochs. Lower is better for TER.

| test set | utts | BLEU | chrF2 | TER | BLEU_lc | chrF2_lc | TER_lc | 1/2/3/4-gram precision | BP |
|---|---|---|---|---|---|---|---|---|---|
| tst-COMMON | 2,641 | **24.22** | 50.76 | 61.80 | 23.54 | 51.44 | 57.85 | 61.0 / 33.2 / 20.5 / 13.3 | 0.889 |
| tst-HE | 600 | **22.85** | 49.35 | 66.16 | 21.07 | 49.80 | 62.76 | 58.8 / 31.9 / 19.8 / 12.5 | 0.876 |

Reproduce with:

```bash
python run.py --stages infer measure \
    --training_config conf/tuning/training_st_conformer.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
```

#### Pretrained model

The converged model is published at
**<https://huggingface.co/espnet/must_c_esp2_st_training_st_conformer>**, packed with
`--stages pack_model upload_model` and `conf/publication.yaml`. The bundle
carries the averaged checkpoint, BOTH BPE vocabularies (an ST bundle missing
either side cannot be loaded), the `global_mvn` statistics the config
references, and `metrics.json` for the numbers above.

```python
from espnet3.publication.inference_model import InferenceModel

model = InferenceModel.from_pretrained(
    "espnet/must_c_esp2_st_training_st_conformer",
    trust_user_code=True,
)
print(model("utt.wav")["text"])
```

`trust_user_code=True` is required because the packed inference config names
this recipe's own dataset modules; the bundle carries them alongside the
checkpoint.


#### Comparison

`egs2/must_c/st1` publishes no results, so there is no like-for-like reference.
The nearest published number is `egs2/must_c_v2/st1`'s `decode_st_conformer`
row -- the same architecture and the same `valid.acc.ave_10best` selection --
at **25.7** BLEU on tst-COMMON, against **24.22** here. That row is MuST-C
**v2**, a larger release than the **v1.2** this recipe uses, so the gap is not
a like-for-like deficit -- treat it as indicative rather than a target.
