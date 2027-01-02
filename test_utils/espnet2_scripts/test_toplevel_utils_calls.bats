#!/usr/bin/env bats

# path.sh does not put the top-level utils/ on PATH, so the data preparation
# scripts have to call its helpers by path. Each test runs one of these scripts
# on a small data directory, with stubs for the Moses commands.

setup() {
    repo=$(cd "$BATS_TEST_DIRNAME/../.." && pwd)
    root=$BATS_TEST_TMPDIR/espnet
    mkdir -p "$root/tools/moses"
    ln -s "$repo/utils" "$root/utils"

    # path.sh sources this file, which adds the Moses stubs to PATH.
    echo "export PATH=$root/tools/moses:\$PATH" > "$root/tools/extra_path.sh"
    cd "$root/tools/moses" || return 1
    printf '#!/bin/sh\nexec tr "[:upper:]" "[:lower:]"\n' > lowercase.perl
    printf '#!/bin/sh\nexec cat\n' > normalize-punctuation.perl
    printf '#!/bin/sh\nexec cat\n' > tokenizer.perl
    # Usage: clean-corpus-n.perl [-ratio r] corpus l1 l2 out min max
    cat << 'EOF' > clean-corpus-n.perl
#!/bin/sh
[ "$1" = -ratio ] && shift 2
cp "$1.$2" "$4.$2"
cp "$1.$3" "$4.$3"
EOF
    chmod +x ./*.perl
}

# enter_recipe <corpus>/<task>: work in a copy of the recipe directory
enter_recipe() {
    src=$repo/egs2/$1
    mkdir -p "$root/egs2/$1/local"
    cd "$root/egs2/$1" || return 1
    ln -s "$src/utils" "$src/path.sh" .
    ln -s "$src"/local/* local/
    touch cmd.sh db.sh
}

# run_script <command>...: run it and check that every command was found
run_script() {
    run "$@"
    echo "$output"
    [ "$status" -eq 0 ]
    [[ "$output" != *"not found"* ]]
    [[ "$output" != *"No such file"* ]]
}

# check_file <file> <expected content>
check_file() {
    diff "$1" <(echo "$2")
}

check_covost2() {
    enter_recipe "covost2/$1"
    # The original process_tsv.py needs pandas.
    rm local/process_tsv.py
    cat << 'EOF' > local/process_tsv.py
import sys

for path, text in zip(sys.argv[4:6], ["Bonjour, Toi!", "Hello, You!"]):
    with open(path, "w") as f:
        f.write(f"spk1-utt1 {text}\nspk1-utt2 {text}\n")
EOF
    mkdir -p data/validated.fr
    touch covost_v2.fr_en.tsv
    for i in 1 2 3; do
        echo "spk1-utt$i spk1" >> data/validated.fr/utt2spk
        echo "spk1-utt$i utt$i.wav" >> data/validated.fr/wav.scp
    done

    run_script local/data_prep_covost2.sh . fr en
    for x in train dev test; do
        check_file "data/$x.fr-en/text.lc.rm.fr" $'spk1-utt1 bonjour toi\nspk1-utt2 bonjour toi'
        check_file "data/$x.fr-en/text.lc.rm.en" $'spk1-utt1 hello you\nspk1-utt2 hello you'
        check_file "data/$x.fr-en/utt2spk" $'spk1-utt1 spk1\nspk1-utt2 spk1'
        grep -q '^, ' "data/local/$x.fr-en/punctuation.en"
        grep -q '^, ' "data/local/$x.fr-en/punctuation.clean.en"
    done
}

@test "covost2 asr1 prepares the translation data" {
    check_covost2 asr1
}

@test "covost2 st1 prepares the translation data" {
    check_covost2 st1
}

@test "covost2 mt1 prepares the translation data" {
    check_covost2 mt1
}

check_fisher_callhome_spanish() {
    enter_recipe "fisher_callhome_spanish/$1"
    corpus=data/local/fisher-callhome-corpus
    mkdir -p "$corpus/bin" "$corpus/mapping" "$corpus/corpus/ldc"
    printf '#!/bin/sh\n' | tee "$corpus/bin/build_fisher.sh" > "$corpus/bin/build_callhome.sh"
    chmod +x "$corpus"/bin/*.sh
    for x in fisher_{train,dev,dev2,test} callhome_{train,devtest,evltest}; do
        mkdir "data/$x"
        # The translation of the second utterance is empty.
        printf 'rec1-A-000%d-000%d Hola, Tu!\n' 1 2 3 4 > "data/$x/text"
        printf 'rec1-A-000%d-000%d rec1-A 0 1\n' 1 2 3 4 > "data/$x/segments"
        echo "rec1-A rec1.wav" > "data/$x/wav.scp"
        printf 'rec1 1\nrec1 2\n' > "$corpus/mapping/$x"
        printf 'Hola, Tu!\nHola, Tu!\n' > "$corpus/corpus/ldc/$x.es"
        for en in en en.0 en.1 en.2 en.3; do
            printf 'Hello, You!\n\n' > "$corpus/corpus/ldc/$x.$en"
        done
    done

    run_script local/normalize_trans.sh fisher callhome
    for x in fisher_{train,dev,dev2,test} callhome_{train,devtest,evltest}; do
        check_file "data/$x/utt2spk" "rec1-A-0001-0002 rec1-A"
        check_file "data/$x/text.lc.rm.es" "rec1-A-0001-0002 hola tu"
        for en in "data/$x"/text.lc.rm.en*; do
            check_file "$en" "rec1-A-0001-0002 hello you"
        done
        for lang in es en; do
            grep -q '^, ' "data/$x/punctuation.$lang"
            grep -q '^, ' "data/$x/punctuation.clean.$lang"
        done
    done
}

@test "fisher_callhome_spanish asr1 normalizes the transcripts" {
    check_fisher_callhome_spanish asr1
}

@test "fisher_callhome_spanish st1 normalizes the transcripts" {
    check_fisher_callhome_spanish st1
}

@test "iwslt14 mt1 prepares the data" {
    enter_recipe iwslt14/mt1
    echo "IWSLT14=$PWD/corpus" > db.sh
    mkdir -p corpus/de-en
    touch corpus/de-en.tgz
    for lang in de en; do
        for x in TED.dev2010 TEDX.dev2012 TED.tst2010 TED.tst2011 TED.tst2012; do
            echo '<seg id="1">Hello, You!</seg>' > "corpus/de-en/IWSLT14.$x.de-en.$lang.xml"
        done
        # Every 23rd line is used for validation.
        for _ in $(seq 23); do
            echo "Hello, You!"
        done > "corpus/de-en/train.tags.de-en.$lang"
    done

    run_script local/data.sh
    for lang in de en; do
        for x in train:22 valid:1 test:5; do
            [ "$(grep -c ' hello you$' "data/${x%:*}/text.lc.rm.$lang")" -eq "${x#*:}" ]
            [ "$(grep -c ' Hello You$' "data/${x%:*}/text.tc.rm.$lang")" -eq "${x#*:}" ]
        done
    done
}

@test "iwslt22_dialect asr1 and st1 normalize the transcripts" {
    for task in asr1 st1; do
        enter_recipe "iwslt22_dialect/$task"
        echo "IWSLT22_DIALECT=corpus" > db.sh
        for x in train dev test1; do
            mkdir -p "data/$x"
            printf 'spk1-utt1 Hello, You!\nspk1-utt2 ...\n' |
                tee "data/$x/text" "data/$x/text.en" > "data/$x/text.ta"
            printf 'spk1-utt1 spk1\nspk1-utt2 spk1\n' > "data/$x/utt2spk"
            echo "spk1 spk1-utt1 spk1-utt2" > "data/$x/spk2utt"
            printf 'spk1-utt1 1.wav\nspk1-utt2 2.wav\n' > "data/$x/wav.scp"
        done

        run_script local/data.sh --stage 3
        for x in train dev test1; do
            check_file "data/$x/utt2spk" "spk1-utt1 spk1"
            # The names are text.tc.rm in asr1 and text.tc.rm.ta in st1.
            check_file "$(ls "data/$x"/text.tc.rm*)" "spk1-utt1 Hello You"
        done
    done
}

@test "jtubespeech asr1 removes too long and too short utterances" {
    enter_recipe jtubespeech/asr1
    mkdir -p corpus/wav16k
    touch corpus/wav16k/spk1.wav
    long=$(printf 'a%.0s' $(seq 100))
    cat << EOF > corpus/segments.txt
spk1_0001 spk1 0.00 5.00 -0.1 hello you
spk1_0002 spk1 5.00 5.05 -0.1 too short
spk1_0003 spk1 6.00 36.00 -0.1 too long
spk1_0004 spk1 36.00 40.00 -0.1 $long
spk1_0005 spk1 40.00 45.00 -0.9 low score
EOF
    # data.sh has the corpus paths of its author.
    rm local/data.sh
    sed -e "s#^odir=.*#odir=corpus#" -e "s#^scores=.*#scores=corpus/segments.txt#" \
        "$repo/egs2/jtubespeech/asr1/local/data.sh" > local/data.sh

    run_script bash local/data.sh --stop-stage 2
    out=data/local/data_ss0622_th-0.3_trim
    check_file "$out/text" "spk1_0001 hello you"
    check_file "$out/utt2spk" "spk1_0001 spk1"
    [[ "$output" == *"change from 4 to 1"* ]]
}

# check_chime4 <real|simu> <REAL|SIMU> <directory with the isolated wav files>
check_chime4() {
    for x in tr05 dt05 et05; do
        mkdir -p "$3/${x}_bus_$1"
        for ch in $(seq 6); do
            touch "$3/${x}_bus_$1/F01_050C0102_BUS.CH$ch.wav"
        done
        echo "Hello you (F01_050C0102_BUS)" > "data/local/data/${x}_$1.dot"
    done

    run_script "local/$1_ext_chime4_data_prep.sh" --track 6 isolated_6ch_track "$PWD/audio"
    for x in tr05 dt05 et05; do
        wav=$PWD/$3/${x}_bus_$1/F01_050C0102_BUS
        check_file "data/${x}_$1_isolated_6ch_track/wav.scp" \
            "F01_050C0102_BUS_$2 sox -M $wav.CH1.wav $wav.CH3.wav $wav.CH4.wav $wav.CH5.wav $wav.CH6.wav -c 5 -t wav - |"
    done
}

@test "chime4 enh1 prepares the real 6-channel data" {
    enter_recipe chime4/enh1
    mkdir -p data/local/data
    check_chime4 real REAL audio
}

@test "chime4 enh1 prepares the simulated 6-channel data" {
    enter_recipe chime4/enh1
    mkdir -p data/local/data
    echo "Hello you (050c0102)" > 050c0100.dot
    echo "$PWD/050c0100.dot" > data/local/data/dot_files.flist
    check_chime4 simu SIMU audio/isolated
    for x in tr05 dt05 et05; do
        [ "$(grep -o 'CH[0-9].Clean.wav' "data/${x}_simu_isolated_6ch_track/spk1.scp" | wc -l)" -eq 5 ]
    done
}

@test "l3das22 enh1 prepares the 8-channel data" {
    enter_recipe l3das22/enh1
    for x in train100 train360_1 train360_2 dev test; do
        dir=corpus/L3DAS22_Task1_$x
        mkdir -p "$dir" "split/L3DAS22_Task1_$x"
        echo "HELLO YOU" > "$dir/spk1-$x.txt"
        for mic in A B; do
            for ch in 1 2 3 4; do
                touch "split/L3DAS22_Task1_$x/spk1-${x/_/-}_${mic}_CH$ch.wav"
            done
        done
    done

    run_script local/l3das22_data_prep.sh corpus split
    for x in train:3 dev:1 test:1; do
        scp=data/${x%:*}_multich/wav.scp
        [ "$(wc -l < "$scp")" -eq "${x#*:}" ]
        [ "$(grep -c 'sox -M .*_A_CH1.wav .*_B_CH4.wav -c 8 -t wav - |$' "$scp")" -eq "${x#*:}" ]
    done
}
