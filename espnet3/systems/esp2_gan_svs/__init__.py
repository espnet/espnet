"""GAN singing voice synthesis system package for ESPnet3.

Holds the system (``system.py``), the ESPnet2 task (``task.py``), under
``src/`` the contract kinds, the training preprocessor, the inference runner,
the GAN trainer and the ``create_token_list`` stage, and under ``metrics/``
the ``ShardedVersaMetric`` of the ``measure`` stage, which splits the shared
``espnet3.components.metrics.versa.VersaMetric`` over several processes.
"""
