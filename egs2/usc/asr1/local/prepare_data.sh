#!/usr/bin/env bash
# Prepares Kaldi-style data directories for USC.
# The corpus ships as ISSAI_USC/{train,dev,test}/<utt>.wav with a matching <utt>.txt.
# Transcripts are already lowercase Latin-script Uzbek without punctuation, so they are used as is.
# Each utterance is its own speaker, as in the original ISSAI recipe (github.com/IS2AI/Uzbek_ASR).
# Apache 2.0

# To be run from one directory above this script.

set -e
set -u
set -o pipefail

if [ $# -ne 1 ]; then
  echo "Usage: $0 <download-dir>" >&2
  exit 1
fi

USC=$1

. ./path.sh

for part in train dev test; do
  # Number of utterances in Table 1 of the paper (arXiv:2107.14419)
  case "${part}" in
    train) expected=100767 ;;
    dev) expected=3783 ;;
    test) expected=3837 ;;
  esac

  src="${USC}/ISSAI_USC/${part}"
  if [ ! -d "${src}" ]; then
    echo "$0: Error: ${src} does not exist." >&2
    exit 1
  fi

  dir=data/${part}
  rm -rf "${dir}"
  mkdir -p "${dir}"
  echo "${dir}"

  for wav in "${src}"/*.wav; do
    uttID=$(basename "${wav}" .wav)
    txt="${src}/${uttID}.txt"
    if [ ! -f "${txt}" ]; then
      echo "$0: Error: no transcript ${txt} for ${wav}." >&2
      exit 1
    fi
    echo "${uttID} $(tr -s ' \n' ' ' < "${txt}" | sed 's/^ *//;s/ *$//')" >> "${dir}/text"
    echo "${uttID} ${wav}" >> "${dir}/wav.scp"
    echo "${uttID} ${uttID}" >> "${dir}/utt2spk"
  done

  utils/utt2spk_to_spk2utt.pl "${dir}/utt2spk" > "${dir}/spk2utt"
  # Fix and check that data dirs are okay!
  utils/fix_data_dir.sh "${dir}"
  utils/validate_data_dir.sh --no-feats "${dir}"

  num_utts=$(wc -l < "${dir}/text" | tr -d ' ')
  if [ "${num_utts}" -ne "${expected}" ]; then
    echo "$0: Warning: ${dir} has ${num_utts} utterances, but the paper reports ${expected}." >&2
  fi
done
