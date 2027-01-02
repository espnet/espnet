#!/usr/bin/env bats

setup() {
    recipe="$BATS_TEST_DIRNAME/../../egs2/kss/tts1"
    cd "$BATS_TEST_TMPDIR" || return 1
    ln -s "$recipe/utils" utils
    ln -s "$recipe/pyscripts" pyscripts
    touch path.sh cmd.sh transcript.v.1.4.txt
    echo 'KSS=.' > db.sh
    for split in tr_no_dev dev eval1; do
        mkdir -p "data/$split"
        echo "kss_1 kss" > "data/$split/utt2spk"
        echo "kss kss_1" > "data/$split/spk2utt"
        echo "kss_1 1.wav" > "data/$split/wav.scp"
        echo "kss_1 가" > "data/$split/text"
    done
}

@test "KSS converts all splits when phn is requested without a stop stage" {
    bash "$recipe/local/data.sh" --stage 3 --text_format phn --g2p korean_jaso_no_space --nj 1
    for split in tr_no_dev dev eval1; do
        cmp "data/$split/utt2spk" "data/${split}_phn/utt2spk"
        [ "$(cat "data/${split}_phn/text")" = "kss_1 ᄀ ᅡ" ]
    done
}

@test "KSS skips phoneme conversion for raw text or an earlier stop stage" {
    bash "$recipe/local/data.sh" --stage 3
    bash "$recipe/local/data.sh" --stage 3 --stop_stage 2 --text_format phn
    [ ! -d data/tr_no_dev_phn ]
}
