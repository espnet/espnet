"""Phone recognition system implementation.

This module defines the system used by phone recognition recipes. A phone
recognizer predicts a sequence of phones (normally IPA) rather than words or
subwords, which changes what a recipe needs from the framework: the token
inventory is fixed by the phone set instead of being learned, and the scores of
interest are phone-level. This family only scores pretrained models, so its
stages are ``create_dataset``, ``infer`` and ``measure``.
"""

import logging
from typing import ClassVar

from espnet3.contract.stages import StageSpec
from espnet3.systems.base.system import BaseSystem

logger = logging.getLogger(__name__)


class PRSystem(BaseSystem):
    """Phone recognition system.

    This system scores a pretrained model: ``create_dataset``, ``infer`` and
    ``measure``. It deliberately does not extend
    :class:`espnet3.systems.esp2_asr.system.ASRSystem`, whose ``train`` trains
    a SentencePiece tokenizer first, and it declares no ``train`` or
    ``collect_stats`` stage of its own: a phone recognizer's inventory is the
    phone set itself, so there is nothing to learn and this PR has not added a
    training/task API for the family.

    Pair it with ``egs3/TEMPLATE/pr`` for the matching config defaults, and with
    :mod:`espnet3.systems.pr.metrics` for PER and PFER.

    Examples:
        A recipe selects this system from its ``run.py``::

            from espnet3.systems.launch import launch
            from espnet3.systems.pr.system import PRSystem

            if __name__ == "__main__":
                launch(PRSystem)

        >>> [s.name for s in PRSystem.stages]
        ['create_dataset', 'infer', 'measure']
    """

    stages: ClassVar[tuple[StageSpec, ...]] = (
        StageSpec(name="create_dataset", config="training", log_dir="data_dir"),
        StageSpec(name="infer", config="inference", log_dir="inference_dir"),
        StageSpec(name="measure", config="metrics", log_dir="inference_dir"),
    )
