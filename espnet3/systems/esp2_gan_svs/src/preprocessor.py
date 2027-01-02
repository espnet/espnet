"""Training preprocessor that hands the singer id to an ESPnet2 SVS model."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from espnet2.train.preprocessor import SVSPreprocessor as ESPnet2SVSPreprocessor


class SVSPreprocessor(ESPnet2SVSPreprocessor):
    """``SVSPreprocessor`` that also takes the singer id as a plain integer.

    ESPnet3 SVS datasets give the singer id ``sids`` as an integer (the
    ``number`` kind). ESPnet2 read it from ``utt2sid`` as a one-element int64
    array, which is what ``CommonCollateFn`` stacks and the model embeds, so
    it is converted to that array before the usual processing. Every other
    field is processed by ESPnet2's ``SVSPreprocessor`` unchanged.
    ``DataOrganizer`` runs it on every training, validation and
    ``collect_stats`` item.

    Examples:
        Declared in a recipe's training config:

        .. code-block:: yaml

            dataset:
              preprocessor:
                _target_: espnet3.systems.esp2_gan_svs.src.preprocessor.SVSPreprocessor
                token_type: phn
                token_list: data/token_list/phn_none/tokens.txt
                fs: 44100
                hop_length: 512

        >>> preprocessor = SVSPreprocessor(train=False, fs=44100)
        >>> preprocessor("utt1", {"sids": 3})["sids"]
        array([3])
    """

    def __call__(self, uid: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Turn ``sids`` into an int64 array, then process the item as ESPnet2 does.

        Args:
            uid: The item's utterance id.
            data: The item.

        Returns:
            The processed item.

        Raises:
            ValueError: If ``sids`` is not an integer singer id.
        """
        if "sids" in data:
            try:
                sid = int(data["sids"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{uid}: sids must be an integer singer id, "
                    f"got {data['sids']!r}."
                ) from error
            data = dict(data)
            data["sids"] = np.asarray([sid], dtype=np.int64)
        return super().__call__(uid, data)
