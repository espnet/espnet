# Transducer system

ASR with transducer models whose losses and search algorithms are chosen in the
configs. The code is in [`espnet3/systems/transducer`](../../../espnet3/systems/transducer).
The stages are those of the ESP2ASR system.

## Losses (`model.losses`)

| Class (`...transducer.src.losses.`) | Loss |
|---|---|
| `rnnt.RNNTLoss` | RNN-T |
| `tdt.TDTLoss` | Token-and-Duration Transducer ([arXiv:2304.06795](https://arxiv.org/abs/2304.06795)) |
| `ctc.CTCLoss` | Auxiliary CTC on the encoder outputs |
| `pruned.PrunedRNNTLoss` | RNN-T on a band chosen by a simple joiner |
| `pruned.PrunedTDTLoss` | TDT on the same kind of band (our combination, not from a paper) |

The pruned losses choose the band, and can smooth the simple loss
(`am_only_scale`, `lm_only_scale`), as k2's pruned RNN-T does; that code is
ported from [k2](https://github.com/k2-fsa/k2) (Apache-2.0,
[`losses/k2_pruning.py`](../../../espnet3/systems/transducer/src/losses/k2_pruning.py)),
so k2 is not a dependency. On top of it, this system uses the band for TDT too,
runs the lattices as Triton kernels and evaluates the joint network in tiles, as
Flash RNN-T does, to train fast in little memory.

Each entry has a `weight`. To add a loss, subclass
`losses.base.BaseTransducerLoss` and name it in the config.

### GPU kernels

The transducer losses (`rnnt`, `tdt` and `pruned`) run their normalization and
lattice recursions as Triton kernels
([`src/kernels`](../../../espnet3/systems/transducer/src/kernels)) and can only
be computed where those run: on a CUDA device with `triton`, which the CUDA
builds of torch include. There is no PyTorch fallback; computing a loss
elsewhere raises an error. Building a model and decoding do not need the
kernels. The joint network is evaluated a tile at a time, as in Flash RNN-T
([arXiv:2610.23409](https://arxiv.org/abs/2610.23409), with other kernels).
Tests of the kernels run on a GPU; `TRITON_INTERPRET=1` runs them on CPU where
`triton` is installed and its interpreter supports the installed NumPy.

The kernels are optimized code written by Claude, sanity-checked by unit tests
against PyTorch reference code in the tests. Those tests need a GPU or
`TRITON_INTERPRET=1`, so CPU CI skips them, and it cannot train a transducer
model either.

With a large vocabulary, lower `max_joint_rows` in proportion to it, which
keeps the size of a tile constant.

## GPU memory and time in training

One training step (forward and backward) of a model with a Conformer encoder of
15 blocks and 256 dimensions and a CTC loss, on 15 s utterances of 60 labels,
with each transducer loss in turn. NVIDIA H200, torch 2.11.0. Memory is the peak of
`torch.cuda.max_memory_allocated`, so it includes weights and activations but
no optimizer state; time is the median of 3 steps. One run on random audio, with
a script that is not part of the repository.

Each column is one setting, `<vocabulary size>, batch <utterances per step>`:
a 5k-token vocabulary at batch sizes 8, 16 and 32, and a 50k-token vocabulary
at batch size 16. Each cell is `<peak GiB> / <seconds per step>`.

| Loss | vocab 5k, batch 8 | vocab 5k, batch 16 | vocab 5k, batch 32 | vocab 50k, batch 16 |
| --- | --- | --- | --- | --- |
| none (CTC only) | 3.37 / 0.048 | 6.51 / 0.066 | 12.75 / 0.116 | 10.67 / 0.081 |
| RNN-T | 10.24 / 0.113 | 13.92 / 0.203 | 19.86 / 0.400 | 14.90 / 1.378 |
| RNN-T, pruned | 3.82 / 0.066 | 7.21 / 0.095 | 13.17 / 0.163 | 10.94 / 0.257 |
| TDT | 4.67 / 0.129 | 7.67 / 0.226 | 13.61 / 0.446 | 10.75 / 1.600 |
| TDT, pruned | 4.10 / 0.068 | 7.68 / 0.099 | 13.64 / 0.169 | 10.94 / 0.275 |

- With pruned losses the step needs little more than CTC alone.
- For RNN-T, `max_joint_rows` was 200000, and a tenth of that for the
  vocab 50k column.

## Search (`inference.yaml`, `model.search`)

| Class (`...transducer.src.search.`) | Model |
|---|---|
| `greedy.GreedySearch` | RNN-T |
| `beam.BeamSearch` (`default`, `tsd`, `maes`) | RNN-T |
| `greedy.TDTGreedySearch` | TDT |
| `label_looping.LabelLoopingSearch` | RNN-T and TDT, batched; `window` > 1 is WIND |

To add one, subclass `search.base.BaseTransducerSearch`.

## Decoding time

Search time only (the encoder outputs are computed beforehand) for 200
utterances of LibriSpeech dev-clean, 1543 s of audio, on an NVIDIA H200. One
run; both models are the 512-dimensional ones of the
[LibriSpeech recipe](../../librispeech/transducer) (91.75M parameters). The
script of this measurement is not part of the repository either.

`Batch` is the number of utterances searched at once. Each cell is
`<seconds> / <WER %>`, one per model, where the seconds are the total for
all 200 utterances (1543 s of audio) and cover the search only: the encoder
forward pass is not included, so this is not the end-to-end decoding time.

| Search | Batch | RNN-T | TDT |
| --- | --- | --- | --- |
| greedy, frame by frame | 1 | 4.29 / 2.35 | 2.09 / 2.68 |
| label looping, window 1 | 1 | 14.55 / 2.35 | 5.42 / 2.68 |
| label looping, window 4 | 1 | 5.85 / 2.35 | 9.94 / 2.68 |
| label looping, window 8 | 1 | 4.31 / 2.35 | 11.64 / 2.68 |
| label looping, window 16 | 1 | 3.78 / 2.35 | 16.92 / 2.68 |
| label looping, window 1 | 32 | 2.66 / 2.35 | 0.95 / 2.68 |
| label looping, window 4 | 32 | 0.94 / 2.35 | 1.85 / 2.68 |
| label looping, window 8 | 32 | 0.61 / 2.35 | 1.82 / 2.68 |
| label looping, window 16 | 32 | 0.49 / 2.35 | 1.97 / 2.68 |
| beam default, size 5 | 1 | 51.85 / 2.45 | - |
| beam TSD, size 5 | 1 | 99.04 / 2.33 | - |
| beam mAES, size 5 | 1 | 16.23 / 2.35 | - |

- A window (WIND) speeds up RNN-T without changing its error rate here: 5.4
  times at window 16 and batch 32.
- For TDT, which already skips frames by its durations, a window made the
  search slower here. Keep `window: 1`.
- With one utterance at a time, label looping is no faster than the
  frame-by-frame search.
- Beam search takes much longer than greedy search, and did not make clearly
  fewer errors here. It is ESPnet2's implementation, one hypothesis at a time;
  nothing has been done yet to speed it up.

## Accuracy next to ESPnet2

LibriSpeech 960h, WER / CER (%). Both models have 91.75M parameters in the
encoder, prediction network and joint network, and a 5000-unit BPE vocabulary.

| Model | Decoding | dev-clean | dev-other | test-clean | test-other |
| --- | --- | --- | --- | --- | --- |
| [this recipe](../../librispeech/transducer), pruned RNN-T | beam 10, no LM | 2.57 / 0.89 | 6.67 / 3.01 | 2.83 / 0.96 | 6.67 / 2.89 |
| this recipe, pruned TDT | greedy, no LM | 2.95 / 1.02 | 7.34 / 3.34 | 3.05 / 1.01 | 7.37 / 3.24 |
| [ESPnet2](../../../egs2/librispeech/asr1) | beam 10, no LM | 2.6 / 0.9 | 6.8 / 3.0 | 2.8 / 0.9 | 6.6 / 2.8 |
| ESPnet2 | beam 10, LM weight 0.4 | 2.2 / 0.8 | 5.7 / 2.7 | 2.4 / 0.9 | 5.6 / 2.5 |

The ESPnet2 numbers are copied from its README. The ones of this recipe are one
run each, average of the 10 best checkpoints.

## Limitations

Not supported yet: streaming, LM fusion, TDT beam search,
batched beam search (ALSD++, AES++, beam WIND), CUDA graphs,
CER/WER during validation, model packing and demos. No transducer library is
needed. Training needs a GPU.

## References

- RNN-T: A. Graves, "Sequence Transduction with Recurrent Neural Networks",
  2012. [arXiv:1211.3711](https://arxiv.org/abs/1211.3711)
- TDT: H. Xu et al., "Efficient Sequence Transduction by Jointly Predicting
  Tokens and Durations", ICML 2023.
  [arXiv:2304.06795](https://arxiv.org/abs/2304.06795)
- Pruned RNN-T: F. Kuang et al., "Pruned RNN-T for Fast, Memory-Efficient ASR
  Training", Interspeech 2022.
  [arXiv:2206.13236](https://arxiv.org/abs/2206.13236)
- Flash RNN-T: M. Ashraf, "Flash RNN-T: Memory-Efficient Joint Network and
  Transducer Loss Computation", preprint, 2026.
  [arXiv:2610.23409](https://arxiv.org/abs/2610.23409)
- Label looping: V. Bataev et al., "Label-Looping: Highly Efficient Decoding
  for Transducers", SLT 2024.
  [arXiv:2406.06220](https://arxiv.org/abs/2406.06220)
- WIND: H. Xu et al., "WIND: Accelerated RNN-T Decoding with Windowed
  Inference for Non-blank Detection", Interspeech 2025.
  [arXiv:2505.13765](https://arxiv.org/abs/2505.13765)
- AES, on which mAES builds: J. Kim, Y. Lee and E. Kim, "Accelerating RNN
  Transducer Inference via Adaptive Expansion Search", IEEE Signal Processing
  Letters, 2020.
  [doi:10.1109/LSP.2020.3036335](https://doi.org/10.1109/LSP.2020.3036335)
