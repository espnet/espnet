#!/usr/bin/env bats

setup() {
    script="$BATS_TEST_DIRNAME/../../egs2/zeroth_korean/asr1/local/download_and_untar.sh"
    cd "$BATS_TEST_TMPDIR" || return 1
    mkdir downloads
    touch downloads/db.tar.gz downloads/AUDIO_INFO
    touch downloads/zeroth.lm.{fg,tg,tgmed,tgsmall}.arpa.gz \
        downloads/zeroth_lexicon downloads/zeroth_morfessor.seg
}

check_links() {
    bash "$script" "$1"
    for file in downloads/zeroth*; do
        link="data/local/lm/${file##*/}"
        [ -L "$link" ]
        [ "$link" -ef "$file" ]
    done
}

@test "Zeroth links resources from a relative corpus path" {
    check_links downloads
}

@test "Zeroth links resources from an absolute corpus path" {
    check_links "$PWD/downloads"
}

@test "Zeroth replaces dangling links left by an earlier run" {
    mkdir -p data/local/lm
    for file in downloads/zeroth*; do
        ln -s "$PWD/missing/${file##*/}" "data/local/lm/${file##*/}"
    done
    check_links "$PWD/downloads"
}
