"""Singing voice synthesis system package for ESPnet3.

Holds the system (``system.py``), the ESPnet2 task (``task.py``) and the
contract kinds, training preprocessor and inference runner (``src/``). GAN
models train with the GAN trainer of ``espnet3.systems.esp2_codec``, and the
``measure`` stage uses the shared
``espnet3.components.metrics.versa.VersaMetric``.
"""
