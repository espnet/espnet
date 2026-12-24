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

With a large vocabulary, lower `max_joint_rows` in proportion to it, which
keeps the size of a tile constant.

## Search (`inference.yaml`, `model.search`)

| Class (`...transducer.src.search.`) | Model |
|---|---|
| `greedy.GreedySearch` | RNN-T |
| `beam.BeamSearch` (`default`, `tsd`, `alsd`, `maes`) | RNN-T |
| `greedy.TDTGreedySearch` | TDT |
| `label_looping.LabelLoopingSearch` | RNN-T and TDT, batched; `window` > 1 is WIND (RNN-T) |

To add one, subclass `search.base.TransducerSearch`.

## Limitations

Not supported yet: streaming, LM fusion, TDT beam search, the k2 pruned loss,
batched beam search (ALSD++, AES++, beam WIND), CUDA graphs,
CER/WER during validation, model packing and demos. The losses are plain
PyTorch, so no transducer library is needed, but they loop over frames in
Python; their speed on a full corpus has not been measured.
