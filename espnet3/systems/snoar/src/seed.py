"""Load the network a SNOAR run starts from: its seed (and first teacher).

:func:`load_seed` accepts every form a trained enhancer comes in:

* an ESPnet3 training checkpoint (``last.ckpt``, an averaged ``*.pth``)
  together with the training config that produced it, so a seed does not
  have to be exported first;
* an ESPnet3 bundle written by ``pack_model`` (a local directory or a model
  tag), opened through :class:`~espnet3.publication.inference_model.InferenceModel`.
  The bundle may hold a SNOAR model or any ESPnet3 enhancement model whose
  inference backend wraps an ESPnet2 ``SeparateSpeech``
  (``espnet3.systems.esp2_enh``);
* a directory written by the ``export`` stage, a Hugging Face repository
  holding one, or an ESPnet2 enhancement model tag.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from espnet3.systems.snoar.src.backbone import (
    EnhNet,
    load_net,
    read_sidecar,
    resolve_model_dir,
    wrap_enh_model,
)

logger = logging.getLogger(__name__)

CHECKPOINT_SUFFIXES = (".ckpt", ".pth", ".pt")


def load_seed(
    source: str | Path,
    config: Optional[str | Path] = None,
    trust_user_code: bool = False,
    mix_consistency: Optional[str] = None,
    fs: Optional[int] = None,
) -> Tuple[EnhNet, Dict[str, Any]]:
    """Return the network stored at ``source`` and what is known about it.

    Args:
        source: A training checkpoint (``*.ckpt``, ``*.pth``), a
            ``pack_model`` bundle directory, an exported model directory, a
            Hugging Face repository or an ESPnet2 / ESPnet3 model tag.
        config: The training config of a checkpoint ``source`` (its
            ``model`` section rebuilds the network). Ignored otherwise.
        trust_user_code: Allow a bundle to import the recipe code it ships
            (see :meth:`InferenceModel.from_packed`).
        mix_consistency: Override the stored mixture-consistency mode.
        fs: Sampling rate passed to the network's encoder.

    Returns:
        ``(net, metadata)``: the network, in train mode on CPU, and its
        metadata. ``metadata["readout"]`` is set when the source records how
        its outputs are read (exported SNOAR models, SNOAR checkpoints and
        bundles); ESPnet2 / ``esp2_enh`` models have none and are read
        ``raw``.

    Raises:
        ValueError: If ``source`` is a checkpoint and ``config`` is not given.
        TypeError: If a bundle's inference backend is not an enhancement
            model SNOAR can train.

    Examples:
        >>> net, meta = load_seed("exp/dnf/last.ckpt",
        ...                       config="conf/training_dnf.yaml")  # doctest: +SKIP
        >>> meta["readout"]  # doctest: +SKIP
        'dnf'
        >>> net, meta = load_seed("exp/dnf/model_pack")  # doctest: +SKIP
    """
    path = Path(str(source))
    if path.is_file():
        if path.suffix not in CHECKPOINT_SUFFIXES:
            raise ValueError(
                f"seed {path} is a file but not a checkpoint "
                f"({', '.join(CHECKPOINT_SUFFIXES)})"
            )
        if config is None:
            raise ValueError(
                f"seed {path} is a training checkpoint: set `init_config` to the "
                "training config that produced it"
            )
        return _load_from_checkpoint(path, config, mix_consistency, fs)
    if path.is_dir() and (path / "meta.yaml").is_file():
        return _load_from_bundle(path, trust_user_code, mix_consistency, fs)
    model_dir = resolve_model_dir(str(source))
    if not Path(model_dir).is_dir():
        bundle = _find_downloaded_bundle(model_dir)
        if bundle is not None:
            return _load_from_bundle(bundle, trust_user_code, mix_consistency, fs)
    net = load_net(model_dir, mix_consistency=mix_consistency, fs=fs)
    return net, read_sidecar(model_dir) if Path(model_dir).is_dir() else {}


def _load_from_checkpoint(
    checkpoint: Path, config: str | Path, mix_consistency: Optional[str], fs
) -> Tuple[EnhNet, Dict[str, Any]]:
    """Rebuild the SNOAR model of ``config``, load ``checkpoint``, take its net."""
    from espnet3.systems.snoar.src.model import load_trained_model

    model = load_trained_model(config, checkpoint)
    net = _copy_net(model.get_inference_net(), mix_consistency, fs)
    logger.info(
        "Loaded seed %s (%s, readout=%s)", checkpoint, model.mode, model.readout
    )
    return net, {
        "readout": model.readout,
        "mode": model.mode,
        "mix_consistency": net.mix_consistency,
        "fs": model.fs,
        "checkpoint": str(checkpoint),
    }


def _load_from_bundle(
    pack_dir: Path, trust_user_code: bool, mix_consistency: Optional[str], fs
) -> Tuple[EnhNet, Dict[str, Any]]:
    """Open a ``pack_model`` bundle with ``InferenceModel`` and take its net."""
    from espnet3.publication.inference_model import InferenceModel
    from espnet3.systems.snoar.inference import SNOAREnhancer

    backend = InferenceModel.from_packed(
        pack_dir, trust_user_code=trust_user_code, device="cpu"
    ).model
    if isinstance(backend, SNOAREnhancer):
        net = _copy_net(backend.net, mix_consistency, fs)
        meta = {"readout": backend.readout, "fs": backend.fs}
    elif hasattr(getattr(backend, "backend", None), "enh_model"):
        separate = backend.backend  # espnet2.bin.enh_inference.SeparateSpeech
        net = wrap_enh_model(
            separate.enh_model,
            vars(separate.enh_train_args),
            mix_consistency=mix_consistency,
            fs=fs,
        )
        meta = {}
    else:
        raise TypeError(
            f"{pack_dir}: the bundle's inference backend "
            f"{type(backend).__name__} is not an enhancement model SNOAR can "
            "train (expected SNOAREnhancer or an esp2_enh Inference)"
        )
    meta["mix_consistency"] = net.mix_consistency
    logger.info("Loaded seed bundle %s (%d outputs)", pack_dir, net.num_outputs)
    return net, meta


def _find_downloaded_bundle(tag: str) -> Optional[Path]:
    """Return the bundle root of an ESPnet3 model tag, or ``None``.

    ESPnet2 model tags (no ``inference_config`` among the artifacts) and
    sources ``espnet_model_zoo`` cannot resolve give ``None``; :func:`load_net`
    then reports the problem.
    """
    try:
        from espnet_model_zoo.downloader import ModelDownloader

        artifacts = ModelDownloader().download_and_unpack(tag)
    except Exception:  # not a model tag: leave the error to load_net
        return None
    if "inference_config" not in artifacts:
        return None
    return Path(artifacts["inference_config"]).parent.parent


def _copy_net(net: EnhNet, mix_consistency: Optional[str], fs) -> EnhNet:
    """Return a CPU copy of ``net`` in train mode with the requested overrides."""
    net = copy.deepcopy(net).cpu()
    if mix_consistency is not None:
        if mix_consistency not in ("none", "uniform", "global", "energy"):
            raise ValueError(
                f"mix_consistency={mix_consistency!r}: expected none, uniform, "
                "global or energy"
            )
        net.mix_consistency = mix_consistency
    if fs is not None:
        net.fs = fs
    for p in net.parameters():
        p.requires_grad_(True)
    net.train()
    return net
