#!/usr/bin/env bats

setup() {
    recipe="$BATS_TEST_DIRNAME/../../egs2/kss/tts1"
    cd "$BATS_TEST_TMPDIR" || return 1
    ln -s "$recipe/utils" utils
    mkdir -p kss/1
    touch kss/1/1_0033.wav
    echo "1/1_0033.wav|나는 20층에 산다.|나는 이십 층에 산다.|unused|4.1|unused" \
        > kss/transcript.v.1.4.txt
}

@test "KSS uses the normalized transcript that matches the recording" {
    bash "$recipe/local/data_prep.sh" kss data/all
    [ "$(cat data/all/text)" = "kss_1_0033 나는 이십 층에 산다." ]
}
