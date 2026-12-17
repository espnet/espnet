# WAXAL Lusoga (sog_asr): data review

Every number in this file is printed by one script, run from the recipe
directory after `create_dataset`:

```bash
python src/data_report.py --out-json data/data_report.json
```

It checks the 8 pinned files against their sha256, decodes every clip once
with the builder's reader (`dataset/builder.py`), and reads the manifests that
`create_dataset` wrote. The JSON keys named below locate each number.

## Source and licence

- Corpus: WAXAL, `google/WaxalNLP` on Hugging Face, Lusoga (`sog`) ASR data,
  pinned to commit `5f4d8ca24f2b9d168b2ee545f1febaaff4b40580`: the 7 parquet
  shards `data/ASR/sog/sog-{train,validation,test}-*.parquet` and the v2
  split map `data/ASR_v2/metadata/split_map/sog.csv`. Each file's sha256 is
  pinned in `dataset/config.yaml` (`files`: 8 verified).
- Provider of the Lusoga data: Makerere University.
- Licence: CC BY-SA 4.0. The dataset card's metadata lists both
  `cc-by-sa-4.0` and `cc-by-4.0`; its per-provider table gives CC-BY-SA-4.0
  for Makerere University (Soga), and the stricter licence is applied. Models
  trained on this data are released under CC BY-SA 4.0 with attribution.
- The provenance record (licence statements, upstream sources, verdict) is in
  `src/provenance/`.
- Accepted flags (gaps in the documentation, not known problems with the
  data; stated so users can judge them):
  1. Licence: the dataset card and the upstream repository say CC BY-SA 4.0,
     the WAXAL paper says CC BY 4.0. The stricter CC BY-SA 4.0 is followed.
  2. Consent: described only in the WAXAL paper ("for research release under
     a permissive license"); no consent form, ethics approval or consent scope
     is published.
  3. Transcription: done by paid local linguists, about 30% checked twice;
     whether they corrected an automatic draft is not stated.
  4. Test transcripts are public elsewhere: third-party copies of the corpus
     exist, some mixing train and test. Training from scratch on this split
     is unaffected; anyone fine-tuning a model that was trained on such
     copies should check for overlap.
- Other documentation gaps: the upstream DOI on the card for the Makerere data
  resolves to an unrelated text corpus, so the upstream could not be verified
  by DOI; the source and licence of the pictures speakers described are not
  stated (the pictures are not distributed); there is no age field, and the
  corpus maintainers state that all voices are adult (18+) without ages.

## Metadata per clip

The parquet files have these fields and no others: `id`, `speaker_id`,
`transcription`, `language` (always `sog`), `gender`, `audio`. Gender is
reported as recorded: `Female`, `Male`, or empty. There is no age field.
Nothing here infers gender or age.

## Splits: v1, v2 and ours

The parquet file names give the original split (v1). The v2 split map
re-assigns the same 7,877 clips to speaker-disjoint splits (`clips_total`;
every clip has a v2 split, `clips_without_v2_split` = 0). This recipe uses v2
only; `train_clean` and `valid_clean` are v2 train and validation after
cleaning, `test_official` is the whole v2 test split, and `test_clean` is v2
test after cleaning (see below).

`versions.*`: clips, hours, speakers, and speakers / hours per gender value.

| version | split | clips | hours | speakers | Female | Male | empty |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| v1 | train | 6,219 | 39.96 | 316 | 141 / 18.68 h | 173 / 20.93 h | 2 / 0.35 h |
| v1 | validation | 841 | 5.34 | 230 | 105 / 2.52 h | 123 / 2.72 h | 2 / 0.09 h |
| v1 | test | 817 | 5.24 | 233 | 105 / 2.47 h | 127 / 2.69 h | 1 / 0.08 h |
| v2 | train | 6,298 | 40.56 | 260 | 113 / 18.71 h | 145 / 21.33 h | 2 / 0.52 h |
| v2 | validation | 786 | 5.08 | 33 | 18 / 2.66 h | 15 / 2.42 h | none |
| v2 | test | 793 | 4.89 | 32 | 14 / 2.30 h | 18 / 2.59 h | none |
| ours | train_clean | 6,117 | 39.46 | 259 | 113 / 18.19 h | 144 / 20.77 h | 2 / 0.50 h |
| ours | valid_clean | 743 | 4.77 | 30 | 16 / 2.46 h | 14 / 2.31 h | none |
| ours | test_official | 793 | 4.89 | 32 | 14 / 2.30 h | 18 / 2.59 h | none |
| ours | test_clean | 782 | 4.80 | 32 | 14 / 2.23 h | 18 / 2.57 h | none |

Hours are the sum of the decoded clip durations (samples / sample rate).

The WAXAL paper (Tables 3-5) reports Lusoga results on a split it describes
as speaker-disjoint. The paper reports a speaker-disjoint split, but its Lusoga counts
(6,219/841/817) match v1, where 99.4% of test clips come from training
speakers; its results are not directly
comparable with those on v2. The 99.4% is 812 of 817 v1 test clips
(`overlap` in `src/data_report.py`).

## Overlap between evaluation and training data

`overlap.*`: share of evaluation clips whose speaker, normalized transcript
or audio (sha256 of the encoded bytes) also occurs in the train split of the
same version.

| version | evaluation split | speaker | transcript | audio |
| --- | --- | ---: | ---: | ---: |
| v1 | test (817) | 812 (99.39%) | 0 | 6 (0.73%) |
| v1 | validation (841) | 837 (99.52%) | 0 | 7 (0.83%) |
| v2 | test (793) | 0 | 0 | 0 |
| v2 | validation (786) | 0 | 0 | 0 |
| ours | test_official vs train_clean | 0 | 0 | 0 |
| ours | test_clean vs train_clean | 0 | 0 | 0 |
| ours | valid_clean vs train_clean | 0 | 0 | 0 |

In v1, 228 of the 233 test speakers also speak in train, and 259 speakers
appear in more than one v1 split. Results on v1 are therefore not
speaker-independent; v2 is.

## Cleaning: from v2 to the clean splits

The rules are in `dataset/filters.py` and `dataset/config.yaml`; the builder
writes every removed clip with all of its reasons to
`data/manifests/removed.tsv`.

1. Split from the v2 map; clips without a v2 split are dropped (none here).
2. One recording, several transcripts: clips with byte-identical audio keep
   only the lowest id.
3. Text normalization (applied to every split, also `test_official`):
   Unicode NFC, lowercase, apostrophe variants to `'`, word-internal
   apostrophes kept, all other punctuation to a space, whitespace collapsed.
4. Remove clips whose transcript (a) carries a tag or annotator note (angle
   brackets, bracketed glosses, multipliers, English note words), (b) has,
   after normalization, a character outside `a-z`, the apostrophe, the space
   and `0-9`, or a word mixing digits and letters, or (c) has a speaking rate
   (normalized characters per second, spaces counted) outside 0.5-2.0 x the
   median of v2 train after step 2 (3.83-15.34 characters per second).
5. `test_clean` only: also remove test clips whose normalized transcript
   appears in the v2 validation split.

`cleaning.by_first_step`: clips removed, by the first step that removes them.

| step | train | validation | test |
| --- | ---: | ---: | ---: |
| 2 (one transcript per recording) | 38 | 7 | 1 |
| 4a (tags, notes) | 22 | 5 | 1 |
| 4b (characters) | 7 | 0 | 0 |
| 4c (speaking rate) | 114 | 31 | 8 |
| 5 (test transcript in validation) | | | 1 |
| total (235) | 181 | 43 | 11 |

`test_official` keeps all 793 test clips (normalized text only); it is the
primary test set. `test_clean` (782) is the secondary one.

## Durations

`versions.*.durations`: seconds; then clips per 5 s bin (lower edge
inclusive). No clip is shorter than 10 s or 50 s or longer.

| split | mean | median | min | max | 10-15 | 15-20 | 20-25 | 25-30 | 30-35 | 35-40 | 40-45 | 45-50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 train | 23.13 | 21.13 | 10.01 | 45.04 | 6 | 2,585 | 1,784 | 922 | 460 | 256 | 194 | 12 |
| v1 validation | 22.84 | 20.70 | 12.31 | 45.04 | 2 | 373 | 240 | 106 | 54 | 42 | 21 | 3 |
| v1 test | 23.07 | 21.02 | 15.44 | 45.79 | 0 | 349 | 240 | 116 | 56 | 23 | 29 | 4 |
| train_clean | 23.23 | 21.31 | 15.16 | 45.04 | 0 | 2,465 | 1,807 | 936 | 465 | 248 | 178 | 18 |
| valid_clean | 23.11 | 20.52 | 10.01 | 45.79 | 8 | 329 | 187 | 107 | 48 | 32 | 31 | 1 |
| test_official | 22.19 | 19.73 | 15.52 | 44.32 | 0 | 412 | 200 | 81 | 44 | 34 | 22 | 0 |

## Words

`versions.*.words`, `unique_words`: whitespace-separated words of the
normalized transcripts.

| split | words | unique words |
| --- | ---: | ---: |
| train_clean | 162,034 | 24,504 |
| valid_clean | 19,895 | 6,137 |
| test_official | 20,893 | 4,720 |
| test_clean | 20,618 | 4,684 |

## One word, two spellings: n and nh

`spelling`: the transcripts write many words both with `n` and with `nh`.
In `train_clean`, 859 words containing `nh` also occur with every `nh`
written as `n` (`word_pairs_n_vs_nh`). Examples (occurrences, n / nh):

| n | nh | n count | nh count |
| --- | --- | ---: | ---: |
| kino | kinho | 361 | 416 |
| ne | nhe | 424 | 752 |
| eno | enho | 435 | 810 |
| einuma | einhuma | 15 | 446 |

The choice is not one speaker's or transcriber's habit: of the speakers who
use either form, 41 use only `kino`, 37 only `kinho` and 69 both
(`kino_kinho_speakers`). Word boundaries vary too: `mu ibbanga` occurs 7
times and `mwibbanga` 20 times (`phrase_occurrences`).

Word error rate counts a word written with the other spelling as an error.
The transcripts are used as published; this recipe does not merge the
spellings.
