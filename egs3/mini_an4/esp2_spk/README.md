# Mini AN4 esp2_spk recipe

A tiny ESPnet3 port of `egs2/mini_an4/spk1` that runs the speaker verification
pipeline in a few minutes on CPU. It exists for integration tests, not for
results.

## Data Preparation

`create_dataset` reads the archive of the ASR recipe in place
(`../esp2_asr/downloads.tar.gz`), so no separate download is needed.
`sph2pipe` must be on `PATH`.

AN4 has 5 training utterances of 3 speakers and 2 test utterances of 2 other
speakers, so the test set alone has no target trial. Validation and scoring
therefore use one trial list over every pair of the 7 utterances
(`data/all/all.trials`, 21 trials of which 2 are target).

## Commands

Run from `egs3/mini_an4/esp2_spk`.

```bash
source path.sh
python run.py --stages create_dataset train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
```

## Results

### RawNet3 (tiny)

- Training configuration: [`conf/training.yaml`](conf/training.yaml), a tiny
  RawNet3 trained for one epoch of 2 iterations.
- Results: not meaningful; the scores only show that every stage ran.
- Published model: none.
