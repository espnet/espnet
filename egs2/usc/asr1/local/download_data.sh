#!/usr/bin/env bash
# Downloads the ISSAI Uzbek Speech Corpus (USC, about 105 hours, 9.5 GB)
# from its Hugging Face mirror: https://huggingface.co/datasets/issai/uzbek_speech_corpus
# Apache 2.0

set -e
set -u
set -o pipefail

if [ $# -ne 1 ]; then
  echo "Usage: $0 <download-dir>" >&2
  exit 1
fi

USC=$1
cd "${USC}"

if [ ! -e ISSAI_USC ]; then
  echo "$0: downloading USC data (it won't re-download if it was already downloaded.)"
  wget --continue https://huggingface.co/datasets/issai/uzbek_speech_corpus/resolve/main/ISSAI_USC.tar.gz || exit 1
  # Extract into a temporary directory and rename it at the end, so that ISSAI_USC
  # exists only after the whole archive has been extracted.
  rm -rf ISSAI_USC.partial
  mkdir ISSAI_USC.partial
  tar xf "ISSAI_USC.tar.gz" -C ISSAI_USC.partial
  mv ISSAI_USC.partial/ISSAI_USC ISSAI_USC
  rm -rf ISSAI_USC.partial
else
  echo "$0: not downloading or un-tarring ISSAI_USC because it already exists."
fi
