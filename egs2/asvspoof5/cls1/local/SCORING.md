# ASVspoof5 official Track 1 scoring

run.sh calls the unchanged ASVspoof5 evaluation.py after the shared CLS
pipeline returns successfully, when the stage range includes 7 or 8.
--skip_eval true skips both inference and scoring. Stage 8 alone scores
existing predictions without training or inference.

Source: https://github.com/asvspoof-challenge/asvspoof5/tree/fe23d3053a0889b305d98c9e4cadf418c213d972/evaluation-package

local/download_scoring.py fetches the pinned entry point and four dependencies
into <expdir>/asvspoof5_official_scoring. Every file is SHA256-checked, including
cached files. Official code is never modified. Python, NumPy, SciPy and pandas
are required.

local/convert_scores.py only converts inputs:
- CLS probabilities, ordered using the inference model config.yaml token list, become
  log(P_bonafide)-log(P_spoof), with higher values indicating bonafide.
- The ten-column public protocol becomes filename/label pairs.
- Outputs are tab-separated scores.tsv and keys.tsv with official headers.
- Duplicate IDs, incomplete coverage and invalid probabilities are rejected.
<!-- ##### ASVSPOOF5: exact zeros use the documented finite floor. ##### -->
- Exact zero probabilities are accepted and handled as described below.

The official command, run inside each split's scoring_asvspoof5 directory, is:

~~~bash
python /path/to/evaluation.py --m t1 --cm scores.tsv --cm_keys keys.tsv
~~~

The official entry point writes track1_result.txt and prints minDCF, EER,
CLLR and actDCF. We do not calculate metrics, set metric costs, or generate
a custom metrics.json. EER/minDCF use the same official defaults as previously.
CLLR/actDCF also depend on calibration; the converted scores are uncalibrated.

Results: <expdir>/cls_<cls_tag>/cls_<split>/scoring_asvspoof5/track1_result.txt
Protocol location: ASVSPOOF5_PROTOCOLS, or ASVSPOOF5/ASVspoof5_protocols.
Only official split names train/dev/eval are supported. The validation split
and test splits are scored, with duplicates removed. Path overrides are honored.

~~~bash
./run.sh --stage 8 --stop_stage 8
~~~

The shared cls.sh, its native stage-8 metrics, and all model/training code
remain unchanged. Input conversion does not rerun inference.

## Configuration and token order

The scoring pass uses the same explicit recipe defaults, `--config` files and
command-line overrides as the shared CLS pipeline. Configuration files are read
first, then explicit options take precedence, following the official parser.

The converter reads `token_list` from the inference model's `config.yaml`.
A token-list filename is resolved from the working directory, matching CLSTask.
The explicit `--token-list` converter option remains available for standalone use.

## Python command overrides

Like the shared cls.sh, the scoring calls accept commands such as
--python "coverage run --append". A relative interpreter path is anchored to
the recipe directory before entering the official scoring output directory.
COVERAGE_FILE (default: .coverage) and an explicit COVERAGE_RCFILE are also
anchored there, so coverage runs append to the same data file across the cd.
Use an explicit COVERAGE_RCFILE when coverage configuration is needed across
working directories. Command words follow the shared pipeline's shell word
splitting convention; this is not an eval of shell syntax.

### Zero probabilities

The converter accepts probabilities in [0, 1] and checks that they sum to one.
For the logarithm only, exact zeros are replaced by the smallest positive normal
float64 value (`sys.float_info.min`, approximately 2.225e-308). Positive values
are unchanged, so existing predictions without zeros retain their scores. The
converter reports the number of replacements on stderr. Negative, non-finite,
and unnormalized inputs remain errors.

This produces finite scores for saturated softmax outputs; it does not recover
the original logits. Saturation can lose ranking information, and the chosen
floor affects extreme log scores and calibration-sensitive CLLR/actDCF. Metric
computation still uses the unchanged official ASVspoof5 evaluation entry point.
