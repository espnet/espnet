#!/usr/bin/env bats

# Run the scoring stage of svs.sh with a stub of the VERSA scorer.

setup() {
    root=$(cd "$BATS_TEST_DIRNAME/../../egs2/TEMPLATE" && pwd)
    mkdir -p "$BATS_TEST_TMPDIR/egs2/corpus/svs1"
    ln -s "$root" "$BATS_TEST_TMPDIR/egs2/TEMPLATE"
    cd "$BATS_TEST_TMPDIR/egs2/corpus/svs1" || return 1
    ln -s "$root"/svs1/{scripts,utils,svs.sh} .
    mkdir -p pyscripts/utils versa/bin
    ln -s "$root/asr1/pyscripts/utils/aggregate_eval.py" pyscripts/utils/
    # The other metrics of this stage read the audio.
    touch pyscripts/utils/evaluate_{semitone,vuv}.py
    touch path.sh versa/__init__.py versa/bin/__init__.py
    echo 'export train_cmd=utils/run.pl cuda_cmd=utils/run.pl decode_cmd=utils/run.pl' > cmd.sh
    export PYTHONPATH=$PWD:$PYTHONPATH

    # Like VERSA: --use_gpu and --strict take no value, and a metric that does
    # not load is only an error with --strict.
    cat << 'EOS' > versa/bin/scorer.py
import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
for name in "pred gt text score_config output_file io".split():
    parser.add_argument(f"--{name}", required=True)
parser.add_argument("--use_gpu", action="store_true")
parser.add_argument("--strict", action="store_true")
args = parser.parse_args()
assert "singmos" in open(args.score_config).read()
with open(args.pred) as f, open(args.output_file, "w") as out:
    for line in f:
        row = {"key": line.split()[0], "mcd": 5.0, "gpu": int(args.use_gpu)}
        out.write(json.dumps(row) + "\n")
if args.strict and os.environ.get("METRIC_FAILS"):
    sys.exit("Strict run did not complete")
EOS

    mkdir -p dump/raw/eval exp/model/tag/eval/wav
    for i in 1 2 3; do
        echo "eval_$i ref$i.wav" >> dump/raw/eval/wav.scp
        echo "eval_$i a" >> dump/raw/eval/text
        echo "eval_$i gen$i.wav" >> exp/model/tag/eval/wav/wav.scp
    done
    avg_result=exp/model/tag/eval/scoring/versa_eval/avg_result.txt
}

score() {
    run ./svs.sh --stage 8 --stop_stage 8 --train_set tr --valid_set dev \
        --test_sets eval --srctexts text --svs_exp exp/model --inference_tag tag \
        --inference_nj 2 "$@"
    echo "$output"
}

@test "svs.sh scores with the default VERSA config on the CPU" {
    score --gpu_inference false
    [ "$status" -eq 0 ]
    grep -qx "mcd: 5.0" "$avg_result"
    grep -qx "gpu: 0.0" "$avg_result"
    grep -qF "## mcd" <<< "$output"
}

@test "svs.sh passes --use_gpu to VERSA" {
    score --gpu_inference true
    [ "$status" -eq 0 ]
    grep -qx "gpu: 1.0" "$avg_result"
}

@test "svs.sh stops when a VERSA metric fails" {
    METRIC_FAILS=1 score --gpu_inference false
    [ "$status" -ne 0 ]
    [ ! -e "$avg_result" ]
}
