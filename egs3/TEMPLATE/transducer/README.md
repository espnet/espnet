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
| `backends.TorchaudioRNNTLoss` | RNN-T computed by torchaudio |
| `backends.WarpRNNTLoss` | RNN-T computed by warp-transducer, with FastEmit |
| `monotonic.MonotonicRNNTLoss` | RNN-T with at most one label per frame |
| `pruned.PrunedRNNTLoss` | RNN-T on a band chosen by a simple joiner |
| `pruned.PrunedTDTLoss` | TDT on the same kind of band (our combination, not from a paper) |
| `memory.FlashRNNTLoss` | Exact RNN-T, joint network in tiles ([arXiv:2610.23409](https://arxiv.org/abs/2610.23409), without its kernels) |
| `memory.FusedBatchRNNTLoss` | Exact RNN-T over sub-batches (NeMo's `fused_batch_size`) |

Each entry has a `weight`. To add a loss, subclass
`losses.base.TransducerLoss` and name it in the config.

### GPU kernels

`FlashRNNTLoss`, `PrunedRNNTLoss`, `TDTLoss` and `PrunedTDTLoss` with
`kernels: true` run their
normalization and lattice recursions as Triton kernels
([`src/kernels`](../../../espnet3/systems/transducer/src/kernels)). This needs a
CUDA device and `triton`, which the CUDA builds of torch include. Tests of the
kernels run on a GPU; `TRITON_INTERPRET=1` runs them on CPU where the
interpreter supports the installed NumPy.

The kernels are optimized code written by Claude, sanity-checked by unit tests
against PyTorch reference code. Those tests need a GPU or
`TRITON_INTERPRET=1`, so CPU CI skips them.

With a large vocabulary, lower `max_joint_rows` in proportion to it, which
keeps the size of a tile constant.

## GPU memory and time in training

One training step (forward and backward) of the 256-dimensional model of the
LibriSpeech recipe with its CTC loss, on 15 s utterances of 60 labels, with
each transducer loss in turn. NVIDIA H200, torch 2.11.0. Memory is the peak of
`torch.cuda.max_memory_allocated`, so it includes weights and activations but
no optimizer state; time is the median of 3 steps. One run on random audio:

```bash
python -m espnet3.systems.transducer.benchmark \
    --config egs3/librispeech/transducer/conf/training_pruned_rnnt.yaml \
    --vocab_sizes 5000 --batch_sizes 8 16 32
```

Peak GiB / seconds per step:

| Loss | 5k, batch 8 | 5k, batch 16 | 5k, batch 32 | 50k, batch 16 |
| --- | --- | --- | --- | --- |
| none (CTC only) | 3.37 / 0.046 | 6.51 / 0.066 | 12.75 / 0.115 | 10.67 / 0.080 |
| RNN-T | 13.63 / 0.245 | 27.03 / 0.341 | 53.77 / 0.538 | OOM |
| RNN-T, torchaudio | 10.24 / 0.118 | 20.25 / 0.253 | crashed | crashed |
| RNN-T, fused batch 4 | 8.43 / 0.724 | 11.41 / 1.365 | 17.33 / 2.859 | 58.51 / 2.598 |
| RNN-T, flash | 13.64 / 0.324 | 17.64 / 0.408 | 28.35 / 0.601 | 78.18 / 1.728 |
| RNN-T, flash + kernels | 10.24 / 0.111 | 13.92 / 0.202 | 19.86 / 0.402 | 14.90 / 1.396 |
| RNN-T, pruned | 5.27 / 0.539 | 8.40 / 0.608 | 15.90 / 0.721 | 25.54 / 1.284 |
| RNN-T, pruned + kernels | 3.82 / 0.085 | 7.21 / 0.208 | 13.17 / 0.203 | 10.98 / 0.281 |
| TDT | 17.03 / 0.470 | 33.83 / 0.554 | 67.38 / 0.735 | OOM |
| TDT + kernels | 4.66 / 0.132 | 7.67 / 0.230 | 13.61 / 0.445 | 10.79 / 1.627 |
| TDT, pruned | 5.26 / 0.992 | 8.40 / 1.264 | 14.61 / 1.276 | 15.27 / 1.920 |
| TDT, pruned + kernels | 4.10 / 0.086 | 7.68 / 0.128 | 13.64 / 0.196 | 10.98 / 0.299 |

- With pruned losses and kernels the step needs little more than CTC alone.
- Pruning without kernels saves memory but is slower than the full lattice.
- Flash without kernels saves nothing at batch 8, where one tile
  (`max_joint_rows: 200000`) holds the whole batch.
- torchaudio's loss ended in a CUDA or runtime error at the sizes marked; the
  cause was not examined. The 50k column uses `max_joint_rows` a tenth as large.

## Search (`inference.yaml`, `model.search`)

| Class (`...transducer.src.search.`) | Model |
|---|---|
| `greedy.GreedySearch` | RNN-T |
| `beam.BeamSearch` (`default`, `tsd`, `alsd`, `maes`) | RNN-T |
| `greedy.TDTGreedySearch` | TDT |
| `label_looping.LabelLoopingSearch` | RNN-T and TDT, batched; `window` > 1 is WIND |

To add one, subclass `search.base.TransducerSearch`.

## Decoding time

Search time only (the encoder outputs are computed beforehand) for 200
utterances of LibriSpeech dev-clean, 1543 s of audio, on an NVIDIA H200. One
run; the RNN-T model is the 512-dimensional and the TDT model the
256-dimensional one of the [LibriSpeech recipe](../../librispeech/transducer),
so their error rates are not comparable.

```bash
python -m espnet3.systems.transducer.benchmark_search \
    --model_config <exp>/model.yaml --model_file <exp>/valid.loss.ave_5best.pth \
    --bpemodel <bpe.model> --split dev-clean \
    --data_src egs3.librispeech_100.esp2_asr.dataset.omniio
```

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
| beam ALSD, size 5 | 1 | 50.04 / 2.59 | - |
| beam mAES, size 5 | 1 | 17.27 / 2.21 | - |

- A window (WIND) speeds up RNN-T without changing its output: 5.4 times at
  window 16 and batch 32.
- For TDT, which already skips frames by its durations, a window made the
  search slower here. Keep `window: 1`.
- With one utterance at a time, label looping is no faster than the
  frame-by-frame search.

## Limitations

Not supported yet: streaming, LM fusion, TDT beam search, the k2 pruned loss,
batched beam search (ALSD++, AES++, beam WIND), CUDA graphs,
CER/WER during validation, model packing and demos. No transducer library is
needed. Without `kernels: true` the losses loop over frames in Python.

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
- ALSD: G. Saon, Z. Tüske and K. Audhkhasi, "Alignment-Length Synchronous
  Decoding for RNN Transducer", ICASSP 2020.
  [doi:10.1109/ICASSP40776.2020.9053040](https://doi.org/10.1109/ICASSP40776.2020.9053040)
- AES, on which mAES builds: J. Kim, Y. Lee and E. Kim, "Accelerating RNN
  Transducer Inference via Adaptive Expansion Search", IEEE Signal Processing
  Letters, 2020.
  [doi:10.1109/LSP.2020.3036335](https://doi.org/10.1109/LSP.2020.3036335)
