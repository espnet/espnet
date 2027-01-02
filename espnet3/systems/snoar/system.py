"""SNOAR system: label-free speech enhancement and self-adaptation.

SNOAR is described in S. Cornell and M. Maciejewski, "SNOAR: Self-training
with Noise filtering, Observation adding, and Remixing for Speech Denoising
Without Clean References", arXiv:2610.20863 (2026).

Stages, in the order ``all`` runs them:

``create_dataset``
    Build the recipe's manifests (shared ``BaseSystem`` stage).
``harvest_noise``
    Write an in-domain noise pool from the speech-free gaps of the training
    recordings (VAD labels or an energy VAD). Needed by DNF and MixIT when no
    external noise corpus is given.
``train``
    Train one of ``supervised``, ``dnf``, ``mixit``, ``snoar``, ``remixit``
    (shared ``BaseSystem`` stage; the objective is the model's ``mode``).
``export``
    Write the trained network (the EMA teacher for SNOAR/RemixIT) as an
    ESPnet2 enhancement model directory plus ``snoar.yaml``. It is what
    ``infer`` and ``espnet3 snoar enhance`` load and what ``pack_model``
    publishes; ESPnet2's own enhancement tools read it too. A following
    training run does not need it: ``model.init`` also takes the training
    checkpoint (with ``model.init_config``) or a ``pack_model`` bundle.
``infer`` / ``measure``
    Enhance the test sets and score them (shared stages).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar

from espnet3.contract.stages import StageSpec
from espnet3.systems.base.system import BaseSystem

logger = logging.getLogger(__name__)


def resolve_last_checkpoint(checkpoint: Path) -> Path:
    """Return the newest ``last*.ckpt`` when ``checkpoint`` is ``last.ckpt``.

    When a run is resumed into a directory that already holds ``last.ckpt``,
    Lightning writes the new last checkpoint as ``last-v1.ckpt`` and leaves
    ``last.ckpt`` at the resume point. Exporting ``last.ckpt`` would then
    silently export the old model.

    Args:
        checkpoint: The configured checkpoint.

    Returns:
        ``checkpoint``, or the most recently written ``last-v*.ckpt`` beside
        it.

    Examples:
        >>> resolve_last_checkpoint(Path("exp/x/model.pth"))
        PosixPath('exp/x/model.pth')
    """
    if checkpoint.name != "last.ckpt":
        return checkpoint
    candidates = [p for p in checkpoint.parent.glob("last*.ckpt") if p.exists()]
    if not candidates:
        return checkpoint
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    if newest != checkpoint:
        logger.warning(
            "export: %s is older than %s; exporting the latter", checkpoint, newest
        )
    return newest


class SNOARSystem(BaseSystem):
    """Stages for DNF / MixIT / supervised seeds and SNOAR self-adaptation.

    Examples:
        >>> names = [s.name for s in SNOARSystem.stages]
        >>> names[:6]
        ['create_dataset', 'harvest_noise', 'train', 'export', 'infer', 'measure']
        >>> names[6:]
        ['pack_model', 'upload_model']
    """

    stages: ClassVar[tuple[StageSpec, ...]] = (
        StageSpec(name="create_dataset", config="training", log_dir="data_dir"),
        StageSpec(
            name="harvest_noise", config="training", log_dir="harvest_noise.log_dir"
        ),
        StageSpec(name="train", config="training", log_dir="exp_dir"),
        StageSpec(name="export", config="training", log_dir="export.out_dir"),
        StageSpec(name="infer", config="inference", log_dir="inference_dir"),
        StageSpec(name="measure", config="metrics", log_dir="metrics_dir"),
        StageSpec(
            name="pack_model",
            config=("training", "publication"),
            log_dir="pack_model.meta_dir",
        ),
        StageSpec(
            name="upload_model", config="publication", log_dir="pack_model.meta_dir"
        ),
    )

    def harvest_noise(self, *args, **kwargs):
        """Write the noise pool from the gaps of the training recordings.

        Configure under ``training_config.harvest_noise``:

        .. code-block:: yaml

            harvest_noise:
              manifest: ${data_dir}/manifest/train.jsonl
              vad: energy          # or a .rttm / Kaldi segments file
              out: ${data_dir}/manifest/noise_train.jsonl
              margin: 0.1
              min_gap: 0.3

        Raises:
            RuntimeError: If the section or one of its paths is missing.
        """
        self._reject_stage_args("harvest_noise", args, kwargs)
        from espnet3.systems.snoar.src.data.manifest import (
            read_manifest,
            write_manifest,
        )
        from espnet3.systems.snoar.src.data.vad import harvest_noise

        harvest_config = self._get_required_config(
            self.training_config,
            "harvest_noise",
            "training_config.harvest_noise must be set for the harvest_noise stage",
        )
        for key in ("manifest", "vad", "out"):
            self._get_required_config(
                harvest_config, key, f"training_config.harvest_noise.{key} must be set"
            )
        rows = harvest_noise(
            read_manifest(harvest_config.manifest),
            vad=str(harvest_config.vad),
            fs=int(harvest_config.get("fs", 16000)),
            margin=float(harvest_config.get("margin", 0.1)),
            min_gap=float(harvest_config.get("min_gap", 0.3)),
        )
        if not rows:
            raise RuntimeError(
                "no noise-only region found; lower harvest_noise.min_gap or give "
                "an external noise corpus as the noise pool instead"
            )
        num_rows = write_manifest(rows, harvest_config.out)
        logger.info(
            "harvest_noise: wrote %d regions -> %s", num_rows, harvest_config.out
        )

    def export(self, *args, **kwargs):
        """Export the trained network as an ESPnet2 enhancement model directory.

        Configure under ``training_config.export``:

        .. code-block:: yaml

            export:
              checkpoint: ${exp_dir}/last.ckpt   # or an averaged *.pth
              out_dir: ${exp_dir}/export

        Raises:
            RuntimeError: If the section is missing.
            FileNotFoundError: If the checkpoint does not exist.
        """
        self._reject_stage_args("export", args, kwargs)
        from espnet3.systems.snoar.src.backbone import save_net
        from espnet3.systems.snoar.src.model import load_trained_model

        export_config = self._get_required_config(
            self.training_config,
            "export",
            "training_config.export must be set for the export stage",
        )
        checkpoint = Path(
            export_config.get(
                "checkpoint", Path(self.training_config.exp_dir) / "last.ckpt"
            )
        )
        checkpoint = resolve_last_checkpoint(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"checkpoint not found: {checkpoint} (run `train` first)"
            )
        model = load_trained_model(self.training_config, checkpoint)
        out = save_net(
            model.get_inference_net(),
            export_config.out_dir,
            extra={
                "readout": model.readout,
                "mode": model.mode,
                "fs": int(self.training_config.get("fs", 16000)),
                "checkpoint": str(checkpoint),
                "num_updates": int(model.num_updates),
            },
        )
        logger.info(
            "export: %s (%s, readout=%s, %d updates) -> %s",
            checkpoint,
            model.mode,
            model.readout,
            int(model.num_updates),
            out,
        )
        max_steps = self.training_config.get("trainer", {}).get("max_steps")
        if max_steps and int(model.num_updates) < int(max_steps):
            logger.warning(
                "export: %s has %d of trainer.max_steps=%d updates; set "
                "export.checkpoint if this is not the checkpoint you meant",
                checkpoint,
                int(model.num_updates),
                int(max_steps),
            )
        return out

    def pack_model(self, *args, **kwargs):
        """Pack the exported model, if the publication config allows this run.

        A recipe whose model card describes one training setup (e.g. the
        URGENT 2025 commercial-use seed) lists the experiments it may be
        published for under ``publication_config.pack_model.allowed_exp_tags``;
        packing any other run, such as the same recipe trained on
        non-commercial data, is refused before anything is written.

        Raises:
            RuntimeError: If ``allowed_exp_tags`` is set and does not hold the
                training config's ``exp_tag``.
        """
        self._reject_stage_args("pack_model", args, kwargs)
        pack_config = (self.publication_config or {}).get("pack_model") or {}
        allowed = pack_config.get("allowed_exp_tags")
        exp_tag = self.training_config.get("exp_tag")
        if allowed is not None and exp_tag not in list(allowed):
            raise RuntimeError(
                f"pack_model: exp_tag {exp_tag!r} is not in "
                f"publication.pack_model.allowed_exp_tags {list(allowed)}; this "
                "publication config (and its model card) is for those runs only"
            )
        return super().pack_model()
