# ASVspoof5 Track 1 Classification Recipe

Bonafide/spoof classification on [ASVspoof 5](https://zenodo.org/records/14498691),
using a frozen WavLM Base frontend (via S3PRL), a Transformer encoder and a linear
head. The configuration follows [MELD cls1](../../meld/cls1) and is an initial,
untuned baseline.

## Dataset

This recipe uses the official Track 1 splits: 182,357 training, 140,950
development and 680,774 evaluation utterances. Track 2 is outside its scope.
Download and extract the audio and protocols from the dataset release, following
its license. Set `ASVSPOOF5` to the directory containing `flac_T`, `flac_D` and
`flac_E_eval` (`flac_E` is also supported), and `ASVSPOOF5_PROTOCOLS` to the
extracted protocol directory. No new splits are created.

## Model

- frontend: `s3prl` (`wavlm_base`), multilayer features, frozen via `freeze_param`
- encoder: Transformer, 4 blocks, 128 dimensions, 4 attention heads
- decoder: linear head with mean pooling
- configuration: [conf/train.yaml](conf/train.yaml), 20 epochs, batch size 16

## Usage

Follow the [ESPnet installation instructions](../../../doc/installation.md),
including `tools/installers/install_s3prl.sh` and
`tools/installers/install_torcheval.sh`. Official scoring also requires NumPy,
SciPy and pandas. Allocate GPU resources before running:

```bash
# From the ESPnet repository root
. ./tools/activate_python.sh
cd egs2/asvspoof5/cls1
export ASVSPOOF5=/path/to/ASVspoof5
export ASVSPOOF5_PROTOCOLS=/path/to/ASVspoof5/ASVspoof5_protocols

./run.sh --stage 1 --stop_stage 4
./run.sh --stage 5 --stop_stage 5 --nj 1 \
    --cls_args "--ngpu 1 --num_workers 32"
./run.sh --stage 6 --stop_stage 6 --ngpu 1 --cls_args "--num_workers 32"
./run.sh --stage 7 --stop_stage 8 --gpu_inference true \
    --inference_nj 1 --inference_model 20epoch.pth
```

Adjust worker counts to available resources. Outputs are stored under `data/`,
`dump/` and `exp/cls_wavlm_base_transformer/`. After inference, `run.sh` invokes
the unchanged official ASVspoof5 scorer for EER, minDCF, CLLR and actDCF; see
[local/SCORING.md](local/SCORING.md). Scores are uncalibrated log probability
ratios. Existing predictions can be re-scored with `./run.sh --stage 8 --stop_stage 8`.

## Results

<!-- ##### ASVSPOOF5: measured results and pretraining conditions. ##### -->
WavLM Base was pretrained on LibriSpeech 960h. Base+ also uses Libri-Light, which
is excluded by the official Open condition; its results are retained only as
out-of-condition references. See the [WavLM model descriptions](https://github.com/microsoft/UniSpeech/tree/main/WavLM#pre-trained-models)
and [evaluation plan, Section 4.2](https://www.asvspoof.org/file/ASVspoof5___Evaluation_Plan_Phase2.pdf).

### Environments

- Python: `3.12.8`
- PyTorch: `2.13.0+cu126`
- ESPnet: `202611`
- ESPnet commit: `82abd3ccb4d0d6f2d5c4a8f28902000609a80f03`
- Training GPU: one NVIDIA GTX 1080 Ti (Base); one NVIDIA RTX 3090 (Base+)
- Full-set inference: GPU sharding, batch size 1, 32 workers per shard.

### WavLM Base

[Checkpoint](https://huggingface.co/Alphawarheads/espnet-asvspoof5/blob/main/wavlm_base/20epoch.pth)
| [Matching configuration](https://huggingface.co/Alphawarheads/espnet-asvspoof5/blob/main/wavlm_base/config.yaml)
| [Model documentation](https://huggingface.co/Alphawarheads/espnet-asvspoof5/blob/main/wavlm_base/README.md)

| Split | EER (%) | minDCF | CLLR (bits) | actDCF |
| --- | ---: | ---: | ---: | ---: |
| dev | 12.25 | 0.2604 | 5.0812 | 0.3129 |
| eval | 12.35 | 0.3060 | 4.9163 | 0.3562 |

### WavLM Base+ (outside the Open condition)

[Checkpoint](https://huggingface.co/Alphawarheads/espnet-asvspoof5/blob/main/20epoch.pth)
| [Matching configuration](https://huggingface.co/Alphawarheads/espnet-asvspoof5/blob/main/config.yaml)
| [Model card](https://huggingface.co/Alphawarheads/espnet-asvspoof5)

| Split | EER (%) | minDCF | CLLR (bits) | actDCF |
| --- | ---: | ---: | ---: | ---: |
| dev | 6.69 | 0.1753 | 5.3690 | 0.3155 |
| eval | 7.02 | 0.1850 | 2.8834 | 0.1992 |

Both tables report epoch-20 checkpoints on the complete dev and eval splits.
Full-set inference used `cls_inference` with external sharding and recipe
stage-8 scoring.

For context, a published WavLM Base + MHFA system reports 4.99% eval EER and
0.141 minDCF ([Li et al., Table VI](https://www.vut.cz/www_base/vav_priloha.php?prilohaID=361451&vavID=212047)).
It uses a different backend and training setup, so this is not a controlled
architecture comparison.
<!-- ##### END RESULTS NOTE ##### -->
