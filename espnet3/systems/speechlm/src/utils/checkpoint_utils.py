"""Checkpoint discovery and loading utilities for SpeechLM."""

from pathlib import Path

from espnet3.systems.speechlm.src.utils.safe_torch_load_utils import safe_torch_load


def latest_checkpoint(exp_dir: Path, pp_degree: int = 1) -> Path | None:
    """Return the highest numbered step with committed DCP metadata.

    Args:
        exp_dir: Experiment output directory containing ``checkpoints/step_*``.
        pp_degree: Pipeline-parallel degree. When greater than 1, every stage
            subdirectory ``pp_XX_YY`` must have a committed ``.metadata`` file.

    Returns:
        Path to the newest complete checkpoint directory, or ``None``.
    """
    if pp_degree < 1:
        raise ValueError(f"pp_degree must be a positive integer, got {pp_degree!r}")

    def _is_complete(path: Path) -> bool:
        if pp_degree == 1:
            return (path / ".metadata").is_file()
        return all(
            (path / f"pp_{rank:02d}_{pp_degree:02d}" / ".metadata").is_file()
            for rank in range(pp_degree)
        )

    complete = (
        path
        for path in (exp_dir / "checkpoints").glob("step_*")
        if path.name.removeprefix("step_").isdecimal() and _is_complete(path)
    )
    return max(
        complete, key=lambda path: int(path.name.removeprefix("step_")), default=None
    )


def load_checkpoint(model, checkpoint_path):
    """Load native SpeechLM model weights from a saved checkpoint file.

    Args:
        model: The model instance to load weights into.
        checkpoint_path: Path to the checkpoint file containing ``"module"``.

    Returns:
        The model instance with loaded weights.

    Raises:
        KeyError: If ``"module"`` key is not found in the checkpoint.
        RuntimeError: If checkpoint loading fails or state dict doesn't match.
    """
    checkpoint = safe_torch_load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["module"]
    model.load_state_dict(state_dict, strict=True)
    return model
