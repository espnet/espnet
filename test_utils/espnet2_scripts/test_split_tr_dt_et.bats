#!/usr/bin/env bats

setup() {
    egs2=$BATS_TEST_DIRNAME/../../egs2
    src=$BATS_TEST_TMPDIR/all
    mkdir "$src"
    # 20 prompts, each read by two speakers.
    for spk in spk1 spk2; do
        for i in $(seq -w 20); do
            echo "$spk-utt$i prompt number $i" >> "$src/text"
            echo "$spk-utt$i $spk" >> "$src/utt2spk"
            echo "$spk-utt$i /audio/$spk-utt$i.wav" >> "$src/wav.scp"
        done
    done
}

# check_split <recipe> <script>
check_split() {
    # path.sh and the utils/ paths are relative to the recipe directory.
    cd "$egs2/$1/asr1" || return 1
    out=$BATS_TEST_TMPDIR
    run "$2" "$src" "$out/train" "$out/dev" "$out/test"
    echo "$output"
    [ "$status" -eq 0 ]
    [[ "$output" != *"command not found"* ]]
    [[ "$output" != *"No such file"* ]]

    # 10% of the prompts go to dev, 10% to test and the rest to train.
    [ "$(wc -l < "$out/dev/text")" -eq 4 ]
    [ "$(wc -l < "$out/test/text")" -eq 4 ]
    [ "$(wc -l < "$out/train/text")" -eq 32 ]
    # Every utterance is in exactly one set.
    cat "$out/train/text" "$out/dev/text" "$out/test/text" | sort > "$out/union"
    diff "$src/text" "$out/union"
    # No prompt is shared between two sets.
    for x in train dev test; do
        cut -d" " -f2- "$out/$x/text" | sort -u
    done | sort | uniq -d > "$out/shared"
    [ ! -s "$out/shared" ]
}

@test "open_li52 splits VoxForge into train, dev and test" {
    check_split open_li52 local/split_tr_dt_et.sh
}

@test "open_li110 splits VoxForge into train, dev and test" {
    check_split open_li110 local/voxforge/split_tr_dt_et.sh
}

@test "voxforge splits the data into train, dev and test" {
    check_split voxforge local/split_tr_dt_et.sh
}

@test "yoloxochitl_mixtec splits the data into train, dev and test" {
    check_split yoloxochitl_mixtec local/split_tr_dt_et.sh
}
