#!/usr/bin/env bash
# Downloads the ISSAI Uzbek Speech Corpus (USC, about 105 hours, 9.5 GB)
# from its Hugging Face mirror: https://huggingface.co/datasets/issai/uzbek_speech_corpus
# Apache 2.0

USC=$1
cd "${USC}"

if [ ! -e ISSAI_USC ]; then
  echo "$0: downloading USC data (it won't re-download if it was already downloaded.)"
  wget --continue https://huggingface.co/datasets/issai/uzbek_speech_corpus/resolve/main/ISSAI_USC.tar.gz || exit 1
  tar xf "ISSAI_USC.tar.gz"
else
  echo "$0: not downloading or un-tarring ISSAI_USC because it already exists."
fi

exit 0
