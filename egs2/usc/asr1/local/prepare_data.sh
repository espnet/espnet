#!/usr/bin/env bash
# Prepares Kaldi-style data directories for USC.
# The corpus ships as ISSAI_USC/{train,dev,test}/<utt>.wav with a matching <utt>.txt.
# Transcripts are already lowercase Latin-script Uzbek without punctuation, so they are used as is.
# Each utterance is its own speaker, as in the original ISSAI recipe (github.com/IS2AI/Uzbek_ASR).
# Apache 2.0

# To be run from one directory above this script.

. ./path.sh

USC=$1

if [ -d "data" ]; then
  echo "data directory exists. skipping data preparation!"
  exit 0
fi

for part in train dev test; do
  dir=data/${part}
  mkdir -p ${dir}
  echo ${dir}

  for wav in "${USC}"/ISSAI_USC/${part}/*.wav; do
    uttID=$(basename "${wav}" .wav)
    txt="${USC}/ISSAI_USC/${part}/${uttID}.txt"
    [ -f "${txt}" ] || continue
    echo "${uttID} $(tr -s ' \n' ' ' < "${txt}" | sed 's/^ *//;s/ *$//')" >> ${dir}/text
    echo "${uttID} ${wav}" >> ${dir}/wav.scp
    echo "${uttID} ${uttID}" >> ${dir}/utt2spk
  done

  utils/utt2spk_to_spk2utt.pl ${dir}/utt2spk > ${dir}/spk2utt
  # Fix and check that data dirs are okay!
  utils/fix_data_dir.sh ${dir}
  utils/validate_data_dir.sh --no-feats ${dir} || exit 1
done
