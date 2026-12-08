# LibriTTS LACE recipe

LACE (Layer-Adaptive Codec Encoding) fine-tuning of a neural codec on LibriTTS, the ESPnet3 recipe of [LACE: Layer-Wise Compression for Dynamic Frame Rate Codecs](https://arxiv.org/abs/2609.17509) (SLT 2026).
LACE wraps the residual vector quantizer of a trained codec so that, before every codebook layer, similar neighbouring frames are merged into segments and each layer runs at its own, lower frame rate.
The compression `rate` controls how much is merged: a higher rate keeps more segments and compresses less.
The model code lives in `espnet3/systems/lace`.
The recipe has one training config for each codec of the paper: `conf/training_lace_dac.yaml`, `conf/training_lace_encodec.yaml` and `conf/training_lace_soundstream.yaml`.
Each names its experiment and the LibriTTS codec of the ESPnet model zoo it fine-tunes, and everything the three share is the default in `egs3/TEMPLATE/lace/conf/training.yaml`.

## Data Preparation

On the first run `create_dataset` downloads the five LibriTTS subsets into `downloads/LibriTTS`, roughly 80 GB, and writes the `train`/`valid`/`test` manifests under `data/manifest`:

```bash
python run.py --stages create_dataset --training_config conf/training_lace_dac.yaml
```

The three training configs read the same manifests, so this runs once.

If LibriTTS is already on disk, point the recipe at it rather than downloading a second copy: set `builder.dataset_path` in `dataset/config.yaml` to the directory that holds the `LibriTTS` folder.
An absolute path is used exactly as written, and a relative one is resolved from the recipe directory.
A subset counts as prepared only once it carries a `.complete` marker, which `create_dataset` writes after extracting that subset; a corpus staged any other way needs the markers created by hand (`touch <dataset_path>/LibriTTS/<subset>/.complete`), or the recipe downloads the subsets again.

`model.pretrained_model_tag` names the codec that is fine-tuned by its Hugging Face id, and `espnet_model_zoo` downloads and caches it on first use.
The three configs name espnet2 models of the ESPnet model zoo (`meta.yaml` with `train_config`), which load as long as their checkpoint matches the current espnet2 code.
A model bundle published from an ESPnet3 codec recipe (its `pack_model` output, uploaded by its `upload_model` stage) is accepted the same way.
To fine-tune a codec you trained with an ESPnet3 codec recipe instead, run its `pack_model` stage and set `model.pretrained_model_dir` to the resulting `model_pack` directory (or `pretrained_model_tag` to the repo its `upload_model` stage pushed to).

## Commands

Run the following commands from `egs3/libritts/lace/`.
`path.sh` activates the tools environment and puts this checkout on `PYTHONPATH`.
The commands use the DAC config.
Pass `conf/training_lace_encodec.yaml` or `conf/training_lace_soundstream.yaml` for the other two codecs.

```bash
. ./path.sh

# 1) Build the manifests
python run.py --stages create_dataset --training_config conf/training_lace_dac.yaml

# 2) Fine-tune the pretrained codec with the LACE wrapper
python run.py --stages train --training_config conf/training_lace_dac.yaml

# 3) Resynthesize the test set at the compression rate set in the config, then score it
python run.py --stages infer measure \
    --training_config conf/training_lace_dac.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml

# 4) Pack a self-contained bundle, then upload it
python run.py --stages pack_model upload_model \
    --training_config conf/training_lace_dac.yaml \
    --inference_config conf/inference.yaml \
    --publication_config conf/publication.yaml

# 5) Build the Gradio demo and push it as a Space
python run.py --stages pack_demo upload_demo \
    --training_config conf/training_lace_dac.yaml \
    --demo_config conf/demo.yaml
```

There is no `collect_stats` stage to run: the chunk-based data loader needs no shape files.

Training writes the wrapped model spec to `exp/${exp_tag}/lace_model.yaml`.
`conf/inference.yaml` rebuilds the model from that spec and loads `exp/${exp_tag}/last.ckpt` on top (`espnet3.systems.lace.src.inference.inference.LACEAudioCoding`); the template's inference contract takes the test set's `audio` and writes the resynthesized waveforms as WAV files listed in `exp/${exp_tag}/inference/test/resyn_audio.scp`.
`measure` scores them against the test set's own waveforms (`dataset:wav_path` in `conf/metrics.yaml`) with versa.
Set `model.rate` in `conf/inference.yaml` to choose the compression rate, and `model.anchor_start_layer` to make later layers reuse the boundaries of earlier ones.
To sweep rates, copy `conf/inference.yaml` under a new name for each rate and change `model.rate`: the output directory is named after the config file, so the runs do not overwrite each other.

`model.compression_model.name` selects how frames are merged.
The three configs inherit `dp_segmentation` from the template, and a training config can set another one:

| Name | Boundary rule | Meaning of `rate` |
|---|---|---|
| `cosine_similarity` | Start a new segment when the cosine similarity to the previous frame drops below a threshold. | The similarity threshold. |
| `density_peak` | VARSTok: grow clusters around density-peak seed frames, up to `max_span` frames, while neighbours stay similar enough. | The similarity threshold. |
| `dp_segmentation` | CodecSlime: dynamic programming for the segmentation with the least L2 distortion. | The segment fraction, `floor(rate * (T - 1)) + 1` segments for `T` frames and at least `ceil(T / max_span)`. |
| `identity` | No merging; the pretrained codec with the wrapper in place, as a no-compression reference. | Ignored. |

For the first two models a higher rate therefore means more segments and less compression, and `dp_segmentation` follows the same direction by construction.
During training a rate is sampled per forward pass in `[min_rate, max_rate]`; validation and inference use a fixed rate.

The bundle `pack_model` writes carries `lace_model.yaml` and the fine-tuned checkpoint; the pretrained codec it names by Hugging Face id is downloaded again when the bundle is loaded.
For a model fine-tuned from `model.pretrained_model_dir`, `lace_model.yaml` holds the architecture of that codec (`codec`, `codec_conf` and `task`) instead of the directory, so its bundle loads without the directory and downloads nothing.
Nothing in the bundle imports recipe code: the packed `conf/inference.yaml` names only installed classes and declares its contract inline. `LACEAudioCoding` rebuilds the codec from configs in the bundle, so the bundle loads only with `trust_user_code=True`, like every ESPnet3 system backend (see `espnet3.utils.untrusted_targets`).
The demo stages require `--training_config` because the demo config resolves `${exp_tag}` from it.
`conf/demo.yaml` points the demo at `${upload_demo.hf_repo}`, so `upload_model` has to publish to that repo before the Space can load a model.

Outside the recipe, a packed or published model loads through `espnet3.publication.InferenceModel`, and any `LACEAudioCoding` argument replaces the packed one:

```python
from espnet3.publication import InferenceModel

# trust_user_code=True: LACE rebuilds the codec from configs in the bundle.
# Load only bundles whose publisher you trust.
model = InferenceModel.from_packed("exp/dac/model_pack", trust_user_code=True, rate=0.25)
resynthesized = model("utt.wav")["resyn_audio"]  # an Audio at 24 kHz
```

A published bundle loads the same way by its Hugging Face id, with `InferenceModel.from_pretrained(tag, trust_user_code=True, rate=...)`.

## Results

### DAC with LACE (DP segmentation)

- Training config: `conf/training_lace_dac.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`

The DAC model of the LACE paper: the LibriTTS DAC of the ESPnet model zoo ([`espnet/libritts_dac_24k`](https://huggingface.co/espnet/libritts_dac_24k)) fine-tuned with the `dp_segmentation` compression model (`max_span: 4`), rates sampled in `[0.25, 1.0]` per quantizer, for 30k updates on 4 GPUs.
The checkpoint was trained with the paper's own code and converted to the checkpoint layout of this recipe.
`conf/training_lace_dac.yaml` is the same configuration written for this recipe.
It is scored on test-clean (4,837 utterances) at rate 0.5 by the `measure` stage with VERSA `signal_metric` and `pseudo_mos`.

| dataset | sdr | si_snr | ci_sdr | utmos | dns_overall | dns_p808 | spk_similarity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test-clean | 9.13 | 7.29 | 9.04 | 3.96 | 3.11 | 3.67 | 0.986 |

#### Pretrained model

- Model: [`espnet/libritts_lace_dac`](https://huggingface.co/espnet/libritts_lace_dac)

```python
from espnet3.publication import InferenceModel

model = InferenceModel.from_pretrained(
    "espnet/libritts_lace_dac", trust_user_code=True, rate=0.5
)
resynthesized = model("utt.wav")["resyn_audio"]  # an Audio at 24 kHz
```

### EnCodec with LACE (DP segmentation)

- Training config: `conf/training_lace_encodec.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`

The EnCodec model of the LACE paper: the LibriTTS EnCodec of the ESPnet model zoo ([`espnet/libritts_encodec_24k`](https://huggingface.co/espnet/libritts_encodec_24k)) fine-tuned with the `dp_segmentation` compression model (`max_span: 4`), rates sampled in `[0.25, 1.0]` per quantizer, for 30k updates on 4 GPUs.
The checkpoint was trained with the paper's own code and converted to the checkpoint layout of this recipe.
`conf/training_lace_encodec.yaml` is the same configuration written for this recipe.
It is scored on test-clean (4,837 utterances) at rate 0.5 by the `measure` stage with VERSA `signal_metric` and `pseudo_mos`.

| dataset | sdr | si_snr | ci_sdr | utmos | dns_overall | dns_p808 | spk_similarity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test-clean | 4.36 | 1.45 | 4.31 | 3.95 | 3.13 | 3.77 | 0.984 |

#### Pretrained model

- Model: [`espnet/libritts_lace_encodec`](https://huggingface.co/espnet/libritts_lace_encodec)

```python
from espnet3.publication import InferenceModel

model = InferenceModel.from_pretrained(
    "espnet/libritts_lace_encodec", trust_user_code=True, rate=0.5
)
resynthesized = model("utt.wav")["resyn_audio"]  # an Audio at 24 kHz
```

### SoundStream with LACE (DP segmentation)

- Training config: `conf/training_lace_soundstream.yaml`
- Inference config: `conf/inference.yaml`
- Metrics config: `conf/metrics.yaml`

The SoundStream model of the LACE paper: the LibriTTS SoundStream of the ESPnet model zoo ([`espnet/libritts_soundstream24k`](https://huggingface.co/espnet/libritts_soundstream24k)) fine-tuned with the `dp_segmentation` compression model (`max_span: 4`), rates sampled in `[0.25, 1.0]` per quantizer, for 30k updates on 4 GPUs.
The checkpoint was trained with the paper's own code and converted to the checkpoint layout of this recipe.
`conf/training_lace_soundstream.yaml` is the same configuration written for this recipe.
It is scored on test-clean (4,837 utterances) at rate 0.5 by the `measure` stage with VERSA `signal_metric` and `pseudo_mos`.

| dataset | sdr | si_snr | ci_sdr | utmos | dns_overall | dns_p808 | spk_similarity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test-clean | 3.12 | 0.03 | 3.07 | 3.73 | 3.09 | 3.74 | 0.974 |

#### Pretrained model

- Model: [`espnet/libritts_lace_soundstream`](https://huggingface.co/espnet/libritts_lace_soundstream)

```python
from espnet3.publication import InferenceModel

model = InferenceModel.from_pretrained(
    "espnet/libritts_lace_soundstream", trust_user_code=True, rate=0.5
)
resynthesized = model("utt.wav")["resyn_audio"]  # an Audio at 24 kHz
```

The per-codec configs expect four GPUs (`num_device: 4`).
For another setup, change `num_device` and `dataloader.train.iter_factory.batch_size` together.

## Citation

```bibtex
@inproceedings{trachu2026lace,
  title     = {{LACE}: Layer-Wise Compression for Dynamic Frame Rate Codecs},
  author    = {Trachu, Thanapat and Cornell, Samuele and Chen, William and Watanabe, Shinji},
  booktitle = {Proc. IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2609.17509}
}
```
