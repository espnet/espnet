"""Native learner checkpoints: writing, validating, restoring, and RNG state."""

import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch


def capture_rng_state(device):
    # Plain values only, so a checkpoint loads with weights_only=True.
    name, keys, position, has_gauss, cached = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, cached),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.device(device).type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng_state(state, device):
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state(
        (name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached)
    )
    torch.set_rng_state(state["torch_cpu"])
    if torch.device(device).type == "cuda":
        if "torch_cuda" not in state:
            raise ValueError("GPU resume requires this rank's CUDA RNG state")
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def _role_layout(train_gpus, rollout_gpus):
    """How many learner ranks and rollout replicas, and whether they share GPUs."""
    train = [item for item in str(train_gpus).split(",") if item]
    rollout = [item for item in str(rollout_gpus).split(",") if item]
    return len(train), len(rollout), bool(set(train) & set(rollout))


def source_fingerprint(sources):
    """Hash the ordered training records, so a reordered manifest is caught.

    ``reward_config`` points into the output directory, which a resume may
    move, so it is left out.
    """
    records = [
        {key: value for key, value in source.items() if key != "reward_config"}
        for source in sources
    ]
    text = json.dumps(records, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def validate_resume_checkpoint(
    checkpoint, config, world_size, source_count=None, fingerprint=None
):
    """Reject a changed objective, horizon, sampler, architecture or rank count."""
    state = checkpoint.get("trainer_state", {})
    step = checkpoint.get("step")
    if (
        state.get("version") != 1
        or not isinstance(step, int)
        or not 0 <= step <= config.steps
    ):
        raise ValueError("Resume requires a complete native trainer checkpoint")
    if state.get("completed_updates") != step or state.get("next_update") != step:
        raise ValueError("Checkpoint optimizer update and data cursor disagree")
    if state.get("consumed_prompts") != step * config.prompts_per_step:
        raise ValueError("Checkpoint prompt cursor differs from optimizer updates")
    expected_order = (
        "torch_randperm_seed_plus_epoch_v1"
        if config.shuffle_train_data
        else "cyclic_v1"
    )
    if (
        state.get("data_seed") != config.data_seed
        or state.get("data_order") != expected_order
    ):
        raise ValueError("Checkpoint data ordering differs from the configured sampler")
    if (
        state.get("world_size") != world_size
        or len(state.get("rank_rng_states", [])) != world_size
    ):
        raise ValueError("Resume requires the checkpoint's original learner rank count")
    if source_count is not None and state.get("source_count") != source_count:
        raise ValueError("Checkpoint source count differs from the training manifest")
    if fingerprint is not None and state.get("source_fingerprint") not in (
        None,
        fingerprint,
    ):
        raise ValueError("Checkpoint record order differs from the training manifest")
    if (
        "scheduler" not in checkpoint
        or checkpoint["scheduler"].get("last_epoch") != step
    ):
        raise ValueError("Checkpoint scheduler and optimizer updates disagree")
    # Output locations and role-local device names may change during a clean
    # recovery; algorithm, initial reference and input locations remain fixed.
    allowed_changes = {"output_dir", "resume_checkpoint", "device", "reference_device"}
    current = config.to_dict()
    original = checkpoint.get("config", {})
    layout = _role_layout(original.get("train_gpus"), original.get("rollout_gpus"))
    if layout[0] == 1 and layout == _role_layout(
        config.train_gpus, config.rollout_gpus
    ):
        # A one-rank local learner trains on the GPU train_gpus names, so moving
        # it to other cards moves those ids with its device; the number of
        # replicas and whether the roles share a card stay fixed.
        allowed_changes |= {"train_gpus", "rollout_gpus"}
    for name, value in current.items():
        if name not in allowed_changes and original.get(name) != value:
            raise ValueError(f"Resume changes frozen configuration: {name}")
    return state


def load_native_model_state(policy, state):
    """Load the same native key space emitted by checkpoint_state_dict()."""
    if set(state) == set(policy.state_dict()):
        policy.load_state_dict(state, strict=True)
    elif hasattr(policy, "model") and set(state) == set(policy.model.state_dict()):
        policy.model.load_state_dict(state, strict=True)
    else:
        raise ValueError("Checkpoint keys differ from the native policy architecture")


def save_checkpoint(
    path, policy, optimizer, step, config, *, scheduler=None, trainer_state=None
):
    """Atomic native snapshot, optionally with collective trainer resume state.

    ``NativeGRPOTrainer.save_training_checkpoint`` supplies all-rank RNG and
    the data cursor. Legacy callers retain their CPU-only RNG snapshot.
    """
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    snapshot = {
        "model": policy.checkpoint_state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "config": config.to_dict(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if scheduler is not None:
        snapshot["scheduler"] = scheduler.state_dict()
    if trainer_state is not None:
        snapshot["trainer_state"] = trainer_state
    torch.save(snapshot, temporary)
    temporary.replace(path)
    # Native .pth permits direct ESPnet inference and exporter reuse.
    native = path.with_name(path.stem + ".native.pth")
    torch.save(snapshot["model"], native)
    if config.train_config:
        shutil.copyfile(config.train_config, path.parent / "espnet_train_config.yaml")
