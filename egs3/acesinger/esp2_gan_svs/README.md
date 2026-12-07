# ACE-Opencpop GAN SVS recipe

Port of [`egs2/acesinger/svs1`](../../../egs2/acesinger/svs1) to ESPnet3 on
`ESP2GANSVSSystem`. ACE-Opencpop ([Shi et al., 2024](https://arxiv.org/abs/2401.17619))
is the Opencpop song set re-sung by 30 ACE Studio singers, with phoneme
alignments and music scores (CC BY-NC 4.0).

## Data Preparation

`create_dataset` downloads
[`espnet/ace-opencpop-segments`](https://huggingface.co/datasets/espnet/ace-opencpop-segments)
from the Hugging Face Hub (41 GB of parquet shards) into
`downloads/ace-opencpop-segments`, then saves each split as a Hugging Face
dataset under `data/hf/<split>` (42 GB). The Hub dataset holds the same
segments, phoneme alignments and music scores that the egs2 recipe builds from
the raw archives. As in egs2, song 2026 is left out of training: 99,190 / 50 /
5,400 segments for train / valid / test. No audio is decoded here; the dataset
decodes each segment when it is read and resamples it from 48 kHz to 44.1 kHz.

```bash
. ./path.sh
python run.py --stages create_dataset \
    --training_config conf/tuning/training_visinger2.yaml
```

After the download, saving the splits takes about 9 minutes with the
16 processes set by `num_workers` in `dataset/config.yaml`.

## Commands

Run the following commands from `egs3/acesinger/esp2_gan_svs/`. `path.sh`
activates the tools environment and puts this checkout on `PYTHONPATH`.

```bash
. ./path.sh
train_config=conf/tuning/training_visinger2.yaml

python run.py --stages create_dataset create_token_list --training_config $train_config
python run.py --stages collect_stats --training_config $train_config
python run.py --stages train --training_config $train_config
python run.py --stages infer measure --training_config $train_config \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
python run.py --stages pack_model upload_model --training_config $train_config \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml \
    --publication_config conf/publication.yaml
```

Run `collect_stats` and `train` as separate commands: `collect_stats` removes
`model.normalize` from the training config it was given, so a `train` stage
in the same command builds the model without global mean/variance
normalization.

`collect_stats` extracts the pitch of every training utterance, about 0.2 s
each on one core, so set `parallel` in the training config to a cluster
backend; the config shows a Slurm example. `train` uses 4 GPUs
(`num_device: 4`). `measure` needs `versa` (`tools/installers/install_versa.sh`)
with `pysptk` and `fastdtw`.

## Results

### VISinger 2

- Training config: `conf/tuning/training_visinger2.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`

Checkpoints are ranked by `valid/generator/loss` and the 5 best are averaged
into `valid.generator.loss.ave_5best.pth`. `conf/inference.yaml` runs that
average with `noise_scale` 0.667 and `noise_scale_dur` 0.8, as egs2's
`decode_vits.yaml`. The scores are VERSA's `mcd_f0` and SingMOS on the test
set (`conf/metrics.yaml`).

| dataset | MCD | F0 RMSE (Hz) | F0 corr | SingMOS |
| --- | --- | --- | --- | --- |
| test | 5.76 | 59.3 | 0.679 | 4.38 |

Trained for 100 of the configured 500 epochs on 4 GPUs; the average is of
epochs 59, 67, 72, 86 and 99 (0-based, as in the checkpoint file names).
SingMOS of the reference recordings is 4.37.

The model was trained with an earlier version of this recipe, which wrote the
resampled audio to 16-bit wav files instead of reading the Hugging Face
dataset. The test inputs (label, score and singer id) and the reference
recordings are the same in both versions; training with the current version
has not been rerun.

#### Pretrained model

- [`espnet/acesinger_esp2_gan_svs_training_visinger2`](https://huggingface.co/espnet/acesinger_esp2_gan_svs_training_visinger2)

```python
# From this directory after `. ./path.sh` and `create_dataset`.
from dataset import Dataset
from espnet3.publication import InferenceModel

model = InferenceModel.from_pretrained(
    "espnet/acesinger_esp2_gan_svs_training_visinger2", trust_user_code=True
)
# The phoneme label, the music score and the singer id of one test item.
item = Dataset(split="test", inference=True)[0]
sample = {"label": item["label"], "score": item["score"], "sids": item["sids"]}
wav = model(sample)["wav"]
```

`trust_user_code=True` is needed because the bundle's inference config
imports `espnet3.systems.esp2_gan_svs.src.contracts`, which registers the
label and score kinds. The output `wav` is an `Audio` at 44.1 kHz.

#### Differences from the egs2 recipe

These are deliberate; each is marked `[DEVIATION]` in the configs.

- **Data comes from the Hub.** egs2 segments the raw ACE Studio recordings
  itself; this recipe reads the published segments and resamples them from
  48 kHz to 44.1 kHz. The content is the same. The splits are called
  `train` / `valid` / `test` instead of `tr_no_dev` / `dev` / `eval`.
- **No duration filtering.** egs2 drops training and validation utterances
  outside 0.1-20 s; every segment here is 0.78-7.94 s long.
- **Larger batches.** egs2 spreads its batch of 8 over 4 GPUs; here each GPU
  gets 8, so one update sees 32 utterances. The learning rate is the same.
- **Model selection.** egs2 runs inference with the last checkpoint; this
  recipe averages the 5 checkpoints with the best validation generator loss.
- **Only the test set is scored.** The validation set has 50 utterances.
- **Metrics.** VERSA's `mcd_f0` (MCD, F0 RMSE, F0 correlation) and SingMOS.
  egs2 also reports semitone accuracy and V/UV error.
