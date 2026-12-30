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

One training step (forward and backward) of the 256-dimensional model of the
LibriSpeech recipe with its CTC loss, on 15 s utterances of 60 labels, with
each transducer loss in turn. NVIDIA H200, torch 2.11.0. Memory is the peak of
`torch.cuda.max_memory_allocated`, so it includes weights and activations but
no optimizer state; time is the median of 3 steps. One run on random audio, with
a script that is not part of the repository.

Peak GiB / seconds per step:

| Loss | 5k, batch 8 | 5k, batch 16 | 5k, batch 32 | 50k, batch 16 |
| --- | --- | --- | --- | --- |
| none (CTC only) | 3.37 / 0.046 | 6.51 / 0.066 | 12.75 / 0.115 | 10.67 / 0.080 |
| RNN-T | 10.24 / 0.111 | 13.92 / 0.202 | 19.86 / 0.402 | 14.90 / 1.396 |
| RNN-T, pruned | 3.82 / 0.085 | 7.21 / 0.208 | 13.17 / 0.203 | 10.98 / 0.281 |
| TDT | 4.66 / 0.132 | 7.67 / 0.230 | 13.61 / 0.445 | 10.79 / 1.627 |
| TDT, pruned | 4.10 / 0.086 | 7.68 / 0.128 | 13.64 / 0.196 | 10.98 / 0.299 |

- With pruned losses the step needs little more than CTC alone.
- The pruned rows were measured before the band was chosen by k2's rule.
- For RNN-T, `max_joint_rows` was 200000, and a tenth of that for the 50k
  column.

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
run; the RNN-T model is the 512-dimensional and the TDT model the
256-dimensional one of the [LibriSpeech recipe](../../librispeech/transducer),
so their error rates are not comparable. The script of this measurement is not
part of the repository either.

Search seconds / WER (%):

| Search | Batch | RNN-T | TDT |
| --- | --- | --- | --- |
| greedy, frame by frame | 1 | 4.38 / 2.40 | 2.37 / 3.17 |
| label looping, window 1 | 1 | 15.59 / 2.40 | 5.95 / 3.17 |
| label looping, window 4 | 1 | 6.39 / 2.40 | 10.39 / 3.17 |
| label looping, window 8 | 1 | 4.55 / 2.40 | 11.70 / 3.17 |
| label looping, window 16 | 1 | 4.09 / 2.40 | 19.14 / 3.17 |
| label looping, window 1 | 32 | 2.90 / 2.40 | 0.97 / 3.17 |
| label looping, window 4 | 32 | 1.13 / 2.40 | 1.76 / 3.17 |
| label looping, window 8 | 32 | 0.69 / 2.40 | 1.75 / 3.17 |
| label looping, window 16 | 32 | 0.54 / 2.40 | 2.36 / 3.17 |
| beam default, size 5 | 1 | 55.19 / 2.31 | - |
| beam TSD, size 5 | 1 | 98.69 / 2.24 | - |
| beam mAES, size 5 | 1 | 17.27 / 2.21 | - |

- A window (WIND) speeds up RNN-T without changing its output: 5.4 times at
  window 16 and batch 32.
- For TDT, which already skips frames by its durations, a window made the
  search slower here. Keep `window: 1`.
- With one utterance at a time, label looping is no faster than the
  frame-by-frame search.
- Beam search takes much longer than greedy search, and gave fewer errors here.
  It is ESPnet2's implementation, one hypothesis at a time; nothing has been
  done yet to speed it up.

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
