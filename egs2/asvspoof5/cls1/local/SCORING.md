# ASVspoof5 Track 1 scoring

Training and inference use the unchanged ESPnet CLS workflow.
This recipe-local step supplements native CLS metrics with EER and minDCF.
It does not train a model or rerun inference.

Official source: https://github.com/asvspoof-challenge/asvspoof5
Pinned revision: fe23d3053a0889b305d98c9e4cadf418c213d972
Module: evaluation-package/calculate_modules.py
SHA256: 1118b9e0bc045f22196b249d950fc50efd0af741bd0488b0164f8a23d1d39e3c

Download the unchanged source outside the recipe. Python and NumPy are required.
Run from cls1, replacing the example paths:

~~~bash
python3 local/download_scoring.py --output-dir /path/to/official-scoring
python3 local/score.py \
    --official-dir /path/to/official-scoring \
    --token-list data/token_list \
    --scores /path/to/prediction/score \
    --protocol /path/to/ASVspoof5.eval.track_1.tsv \
    --output-dir /path/to/scoring-results
~~~

--scores accepts multiple inference-shard files. Use the token list from the
model that produced them and output_all_probabilities=true during inference.
The adapter checks duplicate IDs, complete protocol coverage and probabilities.
It computes log(P_bonafide)-log(P_spoof), without clipping; zero probabilities
raise an error. Higher scores mean bonafide. Optional --utt2original maps legacy
utterance IDs to original protocol IDs.

Official compute_eer and compute_mindcf calculate pooled Track 1 metrics,
with Pspoof=0.05, Cmiss=1 and Cfa=10. Outputs: metrics.json and headerless
two-column scores.tsv. This does not produce the full challenge report or
Track 2 metrics. The shared cls.sh and native scoring stage remain unchanged.

## Automatic scoring from run.sh

After the shared CLS pipeline returns successfully, run.sh computes official
metrics when the requested stage range includes inference (7) or scoring (8).
It respects --skip_eval, --datadir, --expdir, --cls_tag and --test_sets.
Both the validation split and test splits are scored, with duplicates removed.
Only official split names train/dev/eval are supported. Protocols are located
using ASVSPOOF5_PROTOCOLS, or ASVSPOOF5/ASVspoof5_protocols.

Results: <expdir>/cls_<cls_tag>/cls_<split>/scoring_asvspoof5/metrics.json
The downloaded module is cached in <expdir>/asvspoof5_official_scoring.
To score existing predictions without inference or training, run:

~~~bash
./run.sh --stage 8 --stop_stage 8
~~~

This also runs the unchanged native CLS stage-8 metrics. All required outputs
for the selected validation/test splits must already exist.
