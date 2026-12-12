# WAXAL Lusoga ASR recipe

Automatic speech recognition for Lusoga (Soga; `sog` in WAXAL) on the WAXAL
corpus, with the shared ESP2ASR system: a hybrid CTC/attention E-Branchformer
trained from scratch on about 39.5 hours.

The data review (provenance, licence, split overlap, cleaning, speakers,
gender, hours, durations, words, spelling variation) is in
[`src/DATA.md`](src/DATA.md), with the script that recomputes every number
in it.

## Data Preparation

The corpus is WAXAL (`google/WaxalNLP` on Hugging Face), Lusoga ASR data from
Makerere University: speakers describe pictures in their own words; paid local
linguists transcribed the speech. The recipe uses 8 files pinned at commit
`5f4d8ca24f2b9d168b2ee545f1febaaff4b40580`: the 7 parquet shards
`data/ASR/sog/sog-{train,validation,test}-*.parquet` (audio and transcripts,
about 2.4 GB) and the v2 split map `data/ASR_v2/metadata/split_map/sog.csv`.
Each file's sha256 is pinned in `dataset/config.yaml`; a file with another
hash is never used.

```bash
. ./path.sh
# Directory that holds the pinned files, or where the missing ones are
# downloaded (default: ./download).
export WAXAL_LUSOGA=<corpus dir>
python run.py --stages create_dataset --training_config conf/training.yaml
```

`create_dataset` downloads missing files from Hugging Face at the pinned
commit, verifies them, decodes every clip once (about 2 minutes with 8 CPU
workers) and writes one manifest per split to `data/manifests/`; no audio is
copied. A finished build is reused only if it was made from the same pinned
files and the same preprocessing (the filter settings in
`dataset/config.yaml` and `BUILD_VERSION` in `dataset/builder.py`,
fingerprinted in `build_info.json`); otherwise the stage stops and asks you
to remove `data/manifests/` and rebuild. A change to the filter code that
can change the manifests must increase `BUILD_VERSION`. Sites that run the data-provenance tool
(github.com/wavlab-speech/data-provenance-check) can make every download
depend on it: set `PROVENANCE_CHECK` to its `provenance_check.py` and
`PROVENANCE_DIR` to the directory of the site's provenance sheets.

### Splits

Only the v2 split is used. The original v1 split shares speakers between
train and test (812 of 817 v1 test clips have a speaker who is also in v1
train); v2 is speaker-disjoint. The text of every split is normalized the
same way (Unicode NFC, lowercase, apostrophes unified, other punctuation to a
space). Train and validation are then cleaned (`dataset/filters.py`): one
transcript per recording, no tags or annotator notes, no characters outside
`a-z ' 0-9`, and a speaking-rate band. Every removed clip is listed with its
reasons in `data/manifests/removed.tsv`.

| split | clips | hours | speakers | use |
| --- | ---: | ---: | ---: | --- |
| train_clean | 6,117 | 39.46 | 259 | training, tokenizer |
| valid_clean | 743 | 4.77 | 30 | checkpoint selection, decoding tuning |
| test_official | 793 | 4.89 | 32 | test score 1: the whole published v2 test split |
| test_clean | 782 | 4.80 | 32 | test score 2: test_official after the same cleaning, minus 1 clip whose transcript is in validation |

Overlap of the test sets with the training data, measured on the normalized
text and the audio bytes: no test_official clip shares a speaker, a
transcript or its audio with train_clean (0 of 793 each). One test transcript
also occurs in validation; `test_clean` removes it. The build re-runs these
checks and stops if one fails.

### Licence and flags

The Lusoga data is licensed CC BY-SA 4.0 (dataset card and upstream
repository; the WAXAL paper says CC BY 4.0, and the stricter licence is
followed). Models trained with this recipe and published are released under
CC BY-SA 4.0 with attribution to WAXAL and Makerere University. The recipe
code contains no data.

Accepted flags (gaps in the documentation, not known problems with the data):

1. The licence statements differ (CC BY-SA 4.0 vs CC BY 4.0); CC BY-SA 4.0
   is followed.
2. Speaker consent is described only in the WAXAL paper ("for research
   release under a permissive license"); no consent form, ethics approval or
   consent scope is published.
3. Whether the transcribers corrected an automatic draft is not stated.
4. Test transcripts are public in third-party copies of the corpus. Training
   from scratch on this recipe's splits is unaffected; check for overlap
   before fine-tuning a model that may have seen such copies.

Further documentation gaps (upstream DOI, picture prompts, ages) are listed in
`src/DATA.md`. The provenance record is in `src/provenance/`.

## Commands

Run from this directory after `. ./path.sh`.

```bash
# 1) Manifests (see Data Preparation), BPE tokenizer (500 units, train_clean
#    text only), feature statistics; then training in its own invocation:
#    collect_stats removes the normalize layer from the loaded config, so a
#    train stage in the same invocation would use utterance_mvn instead of
#    the configured global_mvn
python run.py --stages create_dataset train_tokenizer collect_stats \
    --training_config conf/training.yaml
python run.py --stages train --training_config conf/training.yaml

# 2) Decoding grid on validation: beam {10, 20} x CTC weight {0.2, 0.3, 0.5}
for c in conf/tuning/inference_valid_beam{10,20}_ctc{02,03,05}.yaml; do
    python run.py --stages infer measure --training_config conf/training.yaml \
        --inference_config "${c}" --metrics_config conf/metrics.yaml
done

# 3) Both test sets, once, with the setting chosen on validation
python run.py --stages infer measure --training_config conf/training.yaml \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
```

The tokenizer reads only `train_clean` text (`dataset/text.py` refuses any
other split).

`src/make_clip_video.py` makes a spectrogram video of one clip with a moving
cursor and several transcripts (for example the reference and model outputs),
with the differing words highlighted; see its docstring. Publish such a video
only with the credit the licence requires.

## Results

### E-Branchformer, from scratch

- Training config: `conf/training.yaml` (E-Branchformer encoder, 12 blocks,
  256 dimensions; Transformer decoder, 6 blocks; 31.9M parameters; CTC weight
  0.3; BPE 500; speed perturbation; SpecAugment off, see below)
- Inference configs: `conf/tuning/inference_valid_*.yaml` (grid),
  `conf/inference.yaml` (test)
- Metrics config: `conf/metrics.yaml`

Checkpoints are ranked by validation accuracy (`valid/acc` on valid_clean)
and the 10 best are averaged into `valid.acc.ave_10best.pth`. Training ran
66 epochs (`trainer.max_epochs: 66`): the run was planned for 100 and stopped
after epoch 66 because validation had plateaued since about epoch 35
(decided on validation only); the 10 best checkpoints are from epochs 33 to
46. Decoding: joint CTC/attention, no language model, batch 4.

Decoding grid on valid_clean; the setting with the lowest CER is used for
test:

| beam | CTC weight | CER | WER |
| ---: | ---: | ---: | ---: |
| 10 | 0.2 | 13.63 | 52.72 |
| 10 | 0.3 | 13.52 | 52.54 |
| 10 | 0.5 | 13.45 | 52.78 |
| 20 | 0.2 | 13.59 | 52.69 |
| 20 | 0.3 | 13.52 | 52.46 |
| 20 | 0.5 | 13.43 | 52.75 |

Chosen: beam 20, CTC weight 0.5 (`conf/inference.yaml`). The six settings
differ by at most 0.2 CER on validation.

Test, decoded once with the chosen setting (beam 20, CTC weight 0.5):

| dataset | WER | CER |
| --- | ---: | ---: |
| test_official | 41.52 | 8.85 |
| test_clean | 41.56 | 8.85 |

Validation CER (13.43) is higher than test CER for this model; the reason
has not been analysed.

WER is much higher than CER partly because the transcripts spell many words
in two ways (`n` or `nh`, for example `kino` and `kinho`), and WER counts the
other spelling as an error (see `src/DATA.md`), and because Lusoga words are
long (6 characters on average), so one character error makes the whole word
wrong.

Environment: date 2026-12-10; Python 3.12.16; PyTorch 2.11.0+cu130; ESPnet
202612.post1; ESPnet git hash e8b2f5461b34b93c5234c33520e2dd6bb551945e (plus
this recipe).

#### Reproducing these results

Run the three command blocks under Commands. The averaged model has sha256
`ae5bbe2d16024f9a69c83ea5da123d2f500dd3b4c95de299747721accd2f11ce`. On one
NVIDIA A40 (batch 4), each grid point took 23 to 27 minutes on valid_clean
and decoding both test sets about 46 minutes. As a check of the pipeline,
decoding the test sets with beam 20 / CTC weight 0.3 through `run.py` gave
CER 8.97 / WER 42.19 on test_official and 8.97 / 42.25 on test_clean.

#### Comparison with published results

The WAXAL paper reports Lusoga results for fine-tuned pretrained models
(Tables 3-5 of the paper). The paper reports a speaker-disjoint split, but
its Lusoga counts (6,219/841/817) match v1, where 99.4% of test clips come
from training speakers; not directly comparable. Our numbers are on the
speaker-disjoint v2 test set.

| model | parameters | training | test split | CER | WER |
| --- | ---: | --- | --- | ---: | ---: |
| this recipe | 31.9M | from scratch, 39.5 h | v2 test_official | 8.85 | 41.52 |
| MMS-1B | about 1B | fine-tuned (paper) | as reported (see above) | 7.5 | 39.8 |
| Whisper large-v3 | about 1.55B | fine-tuned (paper) | as reported (see above) | 11.5 | 47.1 |
| Gemma 3n | about 2B | fine-tuned (paper) | as reported (see above) | 13.8 | 48.3 |

#### Pretrained model

- Hugging Face:
  [AIvry/waxal_lusoga_esp2_asr_e_branchformer](https://huggingface.co/AIvry/waxal_lusoga_esp2_asr_e_branchformer)
  (CC BY-SA 4.0)

### SpecAugment and this corpus

With the SpecAugment settings of `egs3/librispeech_100/esp2_asr` (time
warping, 2 frequency masks of up to 27 bins, 5 time masks of up to 5% of the
utterance), training on this corpus did not learn: validation CTC CER stayed
between 0.89 and 1.00 for 33 epochs. Short ablations, 8 epochs each, same
config otherwise (validation CTC CER at epoch 8):

| change | validation CTC CER, epoch 8 |
| --- | ---: |
| none (SpecAugment on, learning rate 0.002) | 1.000 |
| learning rate 0.0005 | 0.928 |
| SpecAugment off | 0.269 |
| SpecAugment on, features cut above 7.5 kHz | 0.976 |
| SpecAugment on, time masks of fixed width (0-40 frames) | 0.928 |

This recipe therefore trains with SpecAugment off. One property of the
current pipeline was found but is not shown to be the cause: SpecAugment runs
before global mean-variance normalization and fills masked cells with 0, so
on this band-limited (MP3) audio a masked cell of the near-empty top mel band
becomes an outlier of about 67 after normalization, against about 10 for
normal values. Cutting that band (row 4) reduces the outliers from about 67
to about 4.5 but does not restore learning. Reported to ESPnet as
[#7199](https://github.com/espnet/espnet/issues/7199).

## Citation

```bibtex
@article{diack2026waxal,
  title   = {{WAXAL}: A Large-Scale Multilingual African Language Speech Corpus},
  author  = {Diack, Abdoulaye and Nelson, Perry and MohamedKhair, MohamedElfatih
             and Asiedu Brempong, Emmanuel and Venugopalan, Subhashini
             and others},
  journal = {arXiv preprint arXiv:2602.02734},
  year    = {2026}
}
```
