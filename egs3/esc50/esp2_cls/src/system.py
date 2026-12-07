"""ESC-50 system: a packed model that does not need the pretrained BEATs.

BEATs reads its architecture from the ``cfg`` stored in the pretrained
checkpoint (``beats_ckpt_path``), and falls back to a default that is *not*
BEATs-iter3 when no checkpoint is given (no relative position embedding, no
``deep_norm``, ...). The fine-tuned weights replace the pretrained ones, so only
that architecture is needed at inference, not the 360 MB of weights.

:class:`ESC50System` therefore copies the checkpoint's ``cfg`` into the packed
``config.yaml`` as ``beats_config`` and clears ``beats_ckpt_path``. Training is
unchanged and still reads the checkpoint.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from espnet2.torch_utils.safe_torch_load import safe_torch_load
from hydra.utils import call

from espnet3.systems.esp2_cls.system import ESP2CLSSystem

logger = logging.getLogger(__name__)


def read_beats_config(ckpt_path: str | Path) -> dict[str, Any]:
    """Return the architecture config stored in a pretrained BEATs checkpoint.

    Args:
        ckpt_path: Path to ``BEATs_iter3.pt`` or another BEATs checkpoint.

    Returns:
        The checkpoint's ``cfg`` as a plain dict.

    Examples:
        >>> read_beats_config("BEATs_iter3.pt")["encoder_layers"]  # doctest: +SKIP
        12
    """
    return dict(safe_torch_load(str(ckpt_path), map_location="cpu")["cfg"])


def embed_beats_config(config_path: str | Path, beats_config: dict[str, Any]) -> None:
    """Make a training ``config.yaml`` independent of the pretrained BEATs.

    The checkpoint's config goes into ``encoder_conf.beats_config``, under what
    the file already overrides there, which is the order the encoder itself
    applies them in. ``beats_ckpt_path`` is then cleared.

    Args:
        config_path: The packed ``config.yaml``, rewritten in place.
        beats_config: The ``cfg`` read by :func:`read_beats_config`.

    Raises:
        KeyError: If the file has no ``encoder_conf``.

    Examples:
        >>> embed_beats_config("config.yaml", {"deep_norm": True})  # doctest: +SKIP
    """
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    encoder_conf = config["encoder_conf"]
    encoder_conf["beats_config"] = {
        **beats_config,
        **(encoder_conf.get("beats_config") or {}),
    }
    encoder_conf["beats_ckpt_path"] = None
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def _locate(path: str, recipe_root: Path) -> Path:
    """Resolve a checkpoint path as the training run did: cwd, else recipe."""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return recipe_root / candidate


class ESC50System(ESP2CLSSystem):
    """``ESP2CLSSystem`` whose packed model does not need the BEATs checkpoint."""

    def prepare_labels(self, *args, **kwargs):
        """Build labels from a configured source, or use the manifest stage."""
        config = self._get_required_config(
            self.training_config,
            "prepare_labels",
            "training_config.prepare_labels must be set for prepare_labels stage.",
        )
        source = config.get("label_source")
        if source is None:
            return super().prepare_labels(*args, **kwargs)
        self._reject_stage_args("prepare_labels", args, kwargs)
        output_dir = Path(
            self._get_required_config(
                config,
                "save_path",
                "training_config.prepare_labels.save_path must be set.",
            )
        )
        filename = self._get_required_config(
            config, "filename", "training_config.prepare_labels.filename must be set."
        )
        counts = Counter(label for text in call(source) for label in text.split())
        if not counts:
            raise RuntimeError("No label found in the configured label source.")
        labels = [label for label, _ in sorted(counts.items(), key=lambda x: -x[1])]
        for entry in config.get("add_symbol", []):
            try:
                symbol, index = str(entry).split(":")
                index = int(index)
            except ValueError:
                raise RuntimeError(f"Format error: e.g. '<unk>:-1': {entry}") from None
            if index < 0:
                index = len(labels) + 1 + index
            labels.insert(index, symbol.strip())
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / filename).write_text(
            "".join(f"{label}\n" for label in labels), encoding="utf-8"
        )
        logger.info(
            "prepare_labels: wrote %d labels to %s", len(labels), output_dir / filename
        )

    def pack_model(self, *args, **kwargs):
        """Pack the model, then make its ``config.yaml`` self-contained.

        Returns:
            Path to the packed directory.
        """
        out_dir = Path(super().pack_model(*args, **kwargs))
        recipe_root = Path(self.training_config.recipe_dir).resolve()
        exp_dir = Path(self.training_config.exp_dir)
        if not exp_dir.is_absolute():
            exp_dir = recipe_root / exp_dir
        source = yaml.safe_load((exp_dir / "config.yaml").read_text(encoding="utf-8"))
        ckpt = source["encoder_conf"].get("beats_ckpt_path")
        if not ckpt:
            logger.info("beats_ckpt_path is unset; the packed config is unchanged")
            return out_dir
        beats_config = read_beats_config(_locate(ckpt, recipe_root))
        packed = out_dir / exp_dir.resolve().relative_to(recipe_root) / "config.yaml"
        embed_beats_config(packed, beats_config)
        logger.info("Embedded the BEATs config into %s", packed)
        return out_dir
