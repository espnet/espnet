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
- CLS probabilities, ordered using the model token list, become
  log(P_bonafide)-log(P_spoof), with higher values indicating bonafide.
- The ten-column public protocol becomes filename/label pairs.
- Outputs are tab-separated scores.tsv and keys.tsv with official headers.
- Duplicate IDs, incomplete coverage and invalid/zero probabilities are rejected.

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

## Python command overrides

Like the shared cls.sh, the scoring calls accept commands such as
--python "coverage run --append". A relative interpreter path is anchored to
the recipe directory before entering the official scoring output directory.
COVERAGE_FILE (default: .coverage) and an explicit COVERAGE_RCFILE are also
anchored there, so coverage runs append to the same data file across the cd.
Use an explicit COVERAGE_RCFILE when coverage configuration is needed across
working directories. Command words follow the shared pipeline's shell word
splitting convention; this is not an eval of shell syntax.
