"""Zipformer encoder ported from icefall.

Source
    icefall, https://github.com/k2-fsa/icefall
    Directory ``egs/librispeech/ASR/zipformer`` at commit
    bd32d395254517c309a018aab07fcef529167980:
    https://github.com/k2-fsa/icefall/tree/bd32d395254517c309a018aab07fcef529167980/egs/librispeech/ASR/zipformer

License
    icefall is distributed under the Apache License, Version 2.0, the license of
    ESPnet as well:
    https://github.com/k2-fsa/icefall/blob/bd32d395254517c309a018aab07fcef529167980/LICENSE
    The copied files keep their original headers (Copyright 2022-2023 Xiaomi
    Corp.; authors Daniel Povey and Zengwei Yao). The ``../../../../LICENSE`` that
    those headers mention is the file of the icefall repository linked above.
    icefall has no ``NOTICE`` file at that commit.

Paper
    Zengwei Yao, Liyong Guo, Xiaoyu Yang, Wei Kang, Fangjun Kuang, Yifan Yang,
    Zengrui Jin, Long Lin, Daniel Povey, "Zipformer: A faster and better encoder
    for automatic speech recognition", ICLR 2024.
    https://arxiv.org/abs/2310.11230

Files and changes from icefall
    ``zipformer.py``
        Imports; ``Zipformer2`` derives from ``torch.nn.Module`` instead of
        icefall's ``EncoderInterface``; the self-test is removed; reformatted.
    ``subsampling.py``
        Imports.
    ``scaling.py``
        ``k2`` and ``icefall.utils`` are replaced by pure PyTorch (see the module
        docstring); the self-tests are removed; reformatted.
    ``encoder.py``
        Not from icefall's model files: the ESPnet ``AbsEncoder`` wrapper. It
        drives the training schedules as icefall's ``train.py`` does.

The optimizer (ScaledAdam) and the schedule (Eden) that icefall trains this
model with are in ``espnet3/systems/esp2_asr/src/optimizers``.

When updating from icefall, change the commit here and in the module docstrings,
and keep the list of changes complete.
"""
