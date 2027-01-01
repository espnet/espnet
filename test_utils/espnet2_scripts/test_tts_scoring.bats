#!/usr/bin/env bats

# Run the VERSA stage of tts.sh with a stub of the scorer.

setup() {
    template=$(cd "$BATS_TEST_DIRNAME/../../egs2/TEMPLATE/tts1" && pwd)
    cd "$BATS_TEST_TMPDIR" || return 1
    ln -s "$template"/{pyscripts,scripts,utils,tts.sh} .
    mkdir -p conf versa/bin
    touch path.sh versa/__init__.py versa/bin/__init__.py
    echo 'export train_cmd=utils/run.pl cuda_cmd=utils/run.pl decode_cmd=utils/run.pl' > cmd.sh
    echo '- name: stub' > conf/versa.yaml
    export PYTHONPATH=$PWD:$PYTHONPATH

    # Score each utterance, and fail when its reference is missing.
    cat << 'EOS' > versa/bin/scorer.py
import argparse
import json

parser = argparse.ArgumentParser()
for name in "pred gt text score_config cache_folder output_file io".split():
    parser.add_argument(f"--{name}", required=True)
parser.add_argument("--strict", action="store_true", required=True)
args = parser.parse_args()


def read(path):
    with open(path) as f:
        return dict(line.split(maxsplit=1) for line in f)


gt, text = read(args.gt), read(args.text)
open(args.score_config).close()
with open(args.output_file, "w") as f:
    for key in read(args.pred):
        assert key in gt and key in text
        score = {"key": key, "utmos": 4.0 if key.startswith("dev") else 2.0}
        for asr, errors in ("owsm", 1), ("whisper", 0):
            for unit in "wer", "cer":
                counts = {"delete": 0, "insert": 0, "replace": errors, "equal": 3}
                score.update({f"{asr}_{unit}_{k}": v for k, v in counts.items()})
        f.write(json.dumps(score) + "\n")
EOS

    for dset in dev eval1; do
        data=dump/raw/$dset
        wav=exp/model/tag/$dset/wav
        mkdir -p "$data" "$wav"
        for i in 1 2 3; do
            echo "${dset}_$i ref$i.wav" >> "$data/wav.scp"
            echo "${dset}_$i hello" >> "$data/text"
            echo "${dset}_$i gen$i.wav" >> "$wav/wav.scp"
        done
    done
}

@test "tts.sh scores every test set with VERSA" {
    run ./tts.sh --stage 9 --stop_stage 9 --train_set tr --valid_set dev \
        --test_sets "dev eval1" --srctexts text --tts_exp exp/model \
        --inference_tag tag --inference_nj 2
    echo "$output"
    [ "$status" -eq 0 ]
    for x in dev:4.0 eval1:2.0; do
        dir=exp/model/tag/${x%:*}/scoring/versa_eval
        [ "$(cat "$dir"/result.*.txt | wc -l)" -eq 3 ]
        grep -qx "utmos: ${x#*:}" "$dir/avg_result.txt"
        grep -Eqx "sentences: +3|sentences: 3" "$dir/avg_result.txt"
    done
    # The table of each ASR model: 3 sentences, 12 or 9 units
    [ "$(grep -cF '## CER (owsm)' <<< "$output")" -eq 2 ]
    [ "$(grep -cF '|3|12|9|3|0|0|0.250|' <<< "$output")" -eq 4 ]
    [ "$(grep -cF '|3|9|9|0|0|0|0.000|' <<< "$output")" -eq 4 ]
}
