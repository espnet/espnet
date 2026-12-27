#!/usr/bin/env bats

setup() {
    recipe="$BATS_TEST_DIRNAME/../../egs2/kss/tts1"
    cd "$BATS_TEST_TMPDIR" || return 1
    ln -s "$recipe/utils" utils
    mkdir -p kss/1
    touch kss/1/1_0033.wav
    echo "1/1_0033.wav|정신분석학은 20세기에 급격히 발전했다.|정신분석학은 이십 세기에 급격히 발전했다.|unused|4.1|unused" \
        > kss/transcript.v.1.4.txt
}

@test "KSS uses the normalized transcript that matches the recording" {
    bash "$recipe/local/data_prep.sh" kss data/all
    [ "$(cat data/all/text)" = "kss_1_0033 정신분석학은 이십 세기에 급격히 발전했다." ]
}
