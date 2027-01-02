#!/usr/bin/env bats

setup() {
    tmpdir=/tmp/espnet2-test-calculate-rtf-${RANDOM}
    # Create dummy data
    mkdir -p ${tmpdir}/asr_results/logdir
    cp test_utils/asr_inference.1.log ${tmpdir}/asr_results/logdir/
    _sample_shift=$(python3 -c "print(1 / 16000 * 1000)") # in ms

    cat << EOF > $tmpdir/valid
Total audio duration: 693.700 [sec]
Total decoding time: 5186.688 [sec]
RTF: 7.477
Latency: 63252.293 [ms/sentence]
EOF
}

@test "calculate_rtf" {
    _logdir="${tmpdir}/asr_results/logdir"
    utils/calculate_rtf.py \
        --log-dir ${_logdir} \
        --log-name "asr_inference" \
        --input-shift ${_sample_shift} \
        --start-times-marker "speech length" \
        --end-times-marker "best hypo" \
        > "${_logdir}"/calculate_rtf.log

    diff "$tmpdir/valid" "${_logdir}"/calculate_rtf.log
}

marker() {
    local job=$1 time=$2 message=$3
    printf '2024-01-01 00:00:%s (test:1) INFO: %s\n' "$time" "$message" \
        >> "${tmpdir}/asr_results/logdir/asr_inference.${job}.log"
}

check_metrics() {
    local expected_time=$1 expected_rtf=$2
    run utils/calculate_rtf.py \
        --log-dir "${tmpdir}/asr_results/logdir" \
        --log-name asr_inference --input-shift "${_sample_shift}" \
        --start-times-marker "speech length" --end-times-marker "best hypo"
    [ "$status" -eq 0 ]
    [ "$output" = "$(printf 'Total audio duration: 2.000 [sec]\nTotal decoding time: %s [sec]\nRTF: %s\nLatency: 1000.000 [ms/sentence]' "$expected_time" "$expected_rtf")" ]
}

@test "concurrent utterances in one job" {
    rm "${tmpdir}/asr_results/logdir/asr_inference.1.log"
    marker 1 00.000 'speech length: 16000'
    marker 1 00.000 'speech length: 16000'
    marker 1 01.000 'best hypo: a'
    marker 1 01.000 'best hypo: b'
    check_metrics 1.000 0.500
}

@test "partially overlapping utterances in one job" {
    rm "${tmpdir}/asr_results/logdir/asr_inference.1.log"
    marker 1 00.000 'speech length: 16000'
    marker 1 00.500 'speech length: 16000'
    marker 1 01.000 'best hypo: a'
    marker 1 01.500 'best hypo: b'
    check_metrics 1.500 0.750
}

@test "sequential utterances exclude idle gaps" {
    rm "${tmpdir}/asr_results/logdir/asr_inference.1.log"
    marker 1 00.000 'speech length: 16000'
    marker 1 01.000 'best hypo: a'
    marker 1 03.000 'speech length: 16000'
    marker 1 04.000 'best hypo: b'
    check_metrics 2.000 1.000
}

@test "simultaneous independent jobs are summed" {
    rm "${tmpdir}/asr_results/logdir/asr_inference.1.log"
    marker 1 00.000 'speech length: 16000'
    marker 1 01.000 'best hypo: a'
    marker 2 00.000 'speech length: 16000'
    marker 2 01.000 'best hypo: b'
    check_metrics 2.000 1.000
}

teardown() {
    rm -r $tmpdir
}
