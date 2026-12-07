# mini_an4 knnvc recipe

A CI fixture for the ESPnet3 kNN-VC stages, not a voice-conversion system. It uses six AN4 utterances, a fixed random projection (`src/stub_encoder.py`) in place of WavLM-Large, and a tiny HiFi-GAN (16 channels, two upsampling stages) for a two-batch run on CPU. For a recipe intended to produce results, see [LibriSpeech 100h](../../librispeech_100/knnvc/README.md).

## Data Preparation

The recipe reads the bundled AN4 archive at `../esp2_asr/downloads.tar.gz`, linked as `downloads.tar.gz`. `create_dataset` extracts it into `downloads/`; no separate download is needed. One AN4 speaker has a single utterance, so the run also covers a prematching pool with nothing to match against, whose features are written unmatched. One utterance (`cen7-fash-b`) ships without a transcript, so it is only used as a reference, never as a conversion source.

## Commands

Run from this directory. The command extracts the data, encodes and prematches the features (6 utterances in 3 speaker pools), trains the vocoder for 2 batches with both optimizers stepping, and converts 2 source/target-speaker pairs to WAV. It is the sequence `ci/test_integration_espnet3.sh` runs and takes about ten seconds:

```bash
source path.sh
python run.py --stages create_dataset prepare_features train infer \
  --training_config conf/training.yaml \
  --inference_config conf/inference.yaml
```

The `measure` stage scores the converted WAVs with an ASR model that it downloads, so CI skips it.

This two-batch vocoder behind a stub encoder checks that the kNN-VC pipeline runs. The converted audio is not a voice conversion, the scores are not meaningful, and no pretrained model is provided.
