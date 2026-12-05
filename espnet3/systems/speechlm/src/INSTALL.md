# ESPnet SpeechLM installation

SpeechLM can be installed directly with the quick steps below; following the
full ESPnet installation procedure is not required.

Activate a fresh Python environment (conda or venv). Run the commands below
from the ESPnet repository root.

## 1. Install PyTorch

Install `torch`, `torchaudio`, and `torchvision` using the
[PyTorch installer](https://pytorch.org/get-started/locally/), choosing versions
and a CUDA build suitable for your environment.

For example, with CUDA 12.8 wheels:

```bash
pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu128
```

## 2. Install SpeechLM dependencies

For training (includes `wandb` from the `train` extra used by `bin/train.py`):

```bash
pip install -e ".[train,speechlm]"
```

For inference only, `pip install -e ".[speechlm]"` is sufficient.

Native configs select TorchTitan via `trainer.type: titan` (recommended for
Bagpiper). `deepspeed` is optional and is only needed if you run a training
config that sets `trainer.type: deepspeed` or omits `trainer.type`.

Flash Linear Attention (FLA) and TileLang have prebuilt wheels for supported
Linux platforms and do not require `nvcc` to install. Their GPU kernels still
need a supported accelerator at runtime.

## 3. Install CUDA extensions

Install these extensions separately on Linux with a CUDA toolkit (`nvcc`)
and a C++ compiler compatible with the CUDA build of PyTorch chosen above.
Use `--no-build-isolation` so each build uses the installed PyTorch instead
of resolving another version in an isolated build environment.

For models that use `causal-conv1d`, install its build tools and the extension:

```bash
pip install wheel ninja
pip install --no-build-isolation "causal-conv1d>=1.6.2"
```

For FlashAttention, choose the backend for your GPU; see
[FlashAttention on GitHub](https://github.com/Dao-AILab/flash-attention).
For example, install **FlashAttention 3 on H100/H800** from `hopper/`:

```bash
pip install --no-build-isolation \
    'git+https://github.com/Dao-AILab/flash-attention.git#subdirectory=hopper'
```

For this example, set `attn_implementation` to `flash_attention_3`
for the language model and audio encoder.

If no matching wheel exists, pip may compile CUDA extensions locally, requiring
a CUDA toolkit (`nvcc`) and C++ compiler.

## 4. Optional: vLLM serving in a separate environment

Use the [ESPnet vLLM fork](https://github.com/espnet/vllm) for Bagpiper serving.
Keep its environment separate: its PyTorch and Transformers versions may differ
from those used for SpeechLM training. With [uv](https://docs.astral.sh/uv/):

```bash
pip install uv
git clone https://github.com/espnet/vllm.git
cd vllm
uv venv --python 3.12
source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
```

Precompiled extensions require a supported GPU/driver and compatible wheels.
Follow the fork's installation instructions if your platform requires a source
build. Do not install the training environment's CUDA extensions into this venv.

The [Bagpiper instructions](https://github.com/espnet/vllm/tree/main/examples/espnet)
cover checkpoint conversion, serving, and the reference client. Public ESPnet
`.pt` checkpoints need conversion before `vllm serve`:

```bash
.venv/bin/python examples/espnet/convert/convert_bagpiper_ckpt.py \
    /path/to/model.pt /path/to/bagpiper-vllm
MODEL_PATH=/path/to/bagpiper-vllm HOST=127.0.0.1 PORT=8000 \
    bash examples/espnet/serve_bagpiper.sh
```

See the [Bagpiper](../../../../egs2/bagpiper/speechlm1/README.md) and
[Bagpiper-TTS](../../../../egs2/bagpiper_tts/speechlm1/README.md) recipes for inference,
fine-tuning, and checkpoint export instructions.
