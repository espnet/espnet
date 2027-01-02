"""``espnet3 snoar``: adapt a speech enhancer to your own noisy recordings.

    espnet3 snoar adapt recordings/ -o my_enhancer/
    espnet3 snoar enhance noisy.wav -o clean.wav --model my_enhancer/

``adapt`` needs nothing but the noisy audio. It starts from a seed
(``--seed``: an ESPnet2 enhancement tag, by default the URGENT 2025
TF-GridNet, or a directory exported by this system) and self-trains it with
SNOAR on the recordings. With ``--seed dnf`` or ``--seed mixit`` the seed is
itself trained first, label-free, from the recordings plus noise-only audio:
an external noise corpus (``--noise``) or the speech-free gaps of the
recordings found from VAD labels (``--vad file.rttm``) or an energy VAD.

The other verbs expose the steps on their own: ``seed`` trains a DNF or MixIT
seed, ``harvest`` writes a noise pool from VAD gaps, ``manifest`` lists
recordings. Every training verb writes its config to ``<out>/work/``, where
it can be rerun or edited like a recipe config.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from importlib import resources
from pathlib import Path
from typing import Dict, Optional

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

NOISY = "espnet3.systems.snoar.src.data.noisy"


class SNOARCommandError(ValueError):
    """A problem the user can fix, reported by ``espnet3`` without a traceback."""


def load_cli_defaults():
    """Return the CLI defaults shipped next to this module (``cli.yaml``).

    Returns:
        The defaults as an OmegaConf ``DictConfig``.

    Examples:
        >>> int(load_cli_defaults().fs)
        16000
    """
    res = resources.files("espnet3.bin.snoar").joinpath("cli.yaml")
    with resources.as_file(res) as path:
        return OmegaConf.load(path)


# --------------------------------------------------------------------------- #
# Manifests and noise pools
# --------------------------------------------------------------------------- #
def write_recording_manifests(
    audio: str, work: Path, fs: int, valid_fraction: float, valid_max: int
) -> Dict[str, Path]:
    """List ``audio``, check its rate, and write train/valid manifests.

    The validation recordings are picked by a hash of their path, so a rerun
    on the same audio gives the same split. Recordings that share a file name
    get ``_1``, ``_2`` ... appended to their id.

    Args:
        audio: A directory (searched recursively), a list file or one file.
        work: Working directory; the manifests go to ``<work>/manifest/``.
        fs: Required sampling rate of every recording.
        valid_fraction: Fraction of the recordings held out for validation.
        valid_max: Most recordings held out for validation.

    Returns:
        ``{"train": path, "valid": path}``. With a single recording, both
        manifests hold it (validation only monitors training).

    Raises:
        SNOARCommandError: If there is no audio, or a file has another rate.

    Examples:
        >>> paths = write_recording_manifests(
        ...     "recordings/", Path("out/work"), 16000, 0.05, 200
        ... )  # doctest: +SKIP
        >>> sorted(paths)  # doctest: +SKIP
        ['train', 'valid']
    """
    from espnet3.systems.snoar.src.data.manifest import (
        describe_recordings,
        list_audio,
        write_manifest,
    )

    try:
        rows = describe_recordings(list_audio(audio))
    except FileNotFoundError as e:
        raise SNOARCommandError(str(e)) from e
    bad = [r["audio"] for r in rows if r["sample_rate"] != fs]
    if bad:
        raise SNOARCommandError(
            f"{len(bad)} file(s) are not {fs} Hz (e.g. {bad[0]}); resample them "
            "or pass --fs"
        )
    n_valid = min(valid_max, max(1, int(len(rows) * valid_fraction)))
    if len(rows) < 2:
        n_valid = 0
    ranked = sorted(rows, key=lambda r: hashlib.sha1(r["audio"].encode()).hexdigest())
    valid, train = ranked[:n_valid], ranked[n_valid:]
    paths = {"train": work / "manifest" / "train.jsonl"}
    write_manifest(train, paths["train"])
    # A single recording is used for both; validation is monitoring only.
    paths["valid"] = work / "manifest" / "valid.jsonl"
    write_manifest(valid or train, paths["valid"])
    logger.info("recordings: %d train, %d valid", len(train), len(valid))
    return paths


def write_noise_pool(
    noise: Optional[str],
    vad: Optional[str],
    train_manifest: Path,
    work: Path,
    fs: int,
    harvest_config,
) -> tuple[Path, str]:
    """Write the noise pool for a DNF/MixIT seed.

    ``noise`` (a directory or list of noise-only files) wins over ``vad``;
    a ``.jsonl`` given as ``noise`` is used as a ready pool. Without either,
    the energy VAD harvests the recordings' own gaps.

    Args:
        noise: Noise-only audio (directory, list file or pool ``.jsonl``),
            or ``None``.
        vad: Speech labels (``.rttm`` or Kaldi ``segments``) whose gaps are
            the pool, or ``None`` for the energy VAD.
        train_manifest: Manifest of the training recordings.
        work: Working directory; the pool goes to
            ``<work>/manifest/noise.jsonl``.
        fs: Sampling rate of the recordings.
        harvest_config: ``margin`` and ``min_gap`` (seconds) of the harvest.

    Returns:
        ``(pool_path, noise_level)``: ``snr`` for an external corpus, which
        the dataset rescales, and ``native`` for gaps of the recordings.

    Raises:
        SNOARCommandError: If no noise-only audio is found.

    Examples:
        >>> pool, level = write_noise_pool(
        ...     None, None, Path("work/manifest/train.jsonl"), Path("work"),
        ...     16000, load_cli_defaults().harvest,
        ... )  # doctest: +SKIP
        >>> level  # doctest: +SKIP
        'native'
    """
    from espnet3.systems.snoar.src.data.manifest import (
        list_audio,
        read_manifest,
        write_manifest,
    )
    from espnet3.systems.snoar.src.data.vad import harvest_noise

    out = work / "manifest" / "noise.jsonl"
    if noise and noise.endswith(".jsonl"):
        return Path(noise), "native"
    if noise:
        try:
            files = list_audio(noise)
        except FileNotFoundError as e:
            raise SNOARCommandError(str(e)) from e
        rows = [
            {"audio": str(Path(f).resolve()), "start": 0, "end": None} for f in files
        ]
        write_manifest(rows, out)
        return out, "snr"
    rows = harvest_noise(
        read_manifest(train_manifest),
        vad=vad or "energy",
        fs=fs,
        margin=float(harvest_config.margin),
        min_gap=float(harvest_config.min_gap),
    )
    if not rows:
        raise SNOARCommandError(
            "the VAD found no speech-free gap of at least "
            f"{harvest_config.min_gap} s; pass --noise <noise-only audio>"
        )
    write_manifest(rows, out)
    hours = sum(r["end"] - r["start"] for r in rows) / fs / 3600
    print(
        f"[snoar] noise pool: {len(rows)} gaps, {hours:.2f} h ({vad or 'energy'} VAD)",
        file=sys.stderr,
    )
    return out, "native"


# --------------------------------------------------------------------------- #
# Training runs
# --------------------------------------------------------------------------- #
def _build_trainer_overrides(device: str, steps: int) -> dict:
    import torch

    gpu = device != "cpu" and torch.cuda.is_available()
    if device.startswith("cuda") and not gpu:
        raise SNOARCommandError("--device cuda was given but no GPU is available")
    return {
        "max_steps": int(steps),
        "accelerator": "gpu" if gpu else "cpu",
        "devices": 1,
        "precision": "bf16-mixed" if gpu else "32",
    }


def _build_data_entry(manifest: Path, defaults, train: bool, pool=None, level=None):
    args = {
        "manifest": str(manifest),
        "segment_seconds": float(defaults.segment_seconds),
        "fs": int(defaults.fs),
    }
    if pool is not None:
        args.update(
            noise_pool=str(pool),
            noise_level=level,
            noise_snr=list(defaults.external_noise_snr),
        )
    if train:
        # Long enough epochs that validation does not dominate small corpora.
        args["num_items"] = max(1000 * int(defaults.batch_size), 1)
    else:
        args.update(deterministic=True, num_items=int(defaults.valid_max))
    return {"data_src": NOISY, "data_src_args": args}


def run_training(
    name: str,
    work: Path,
    out_dir: Path,
    model: dict,
    data: dict,
    defaults,
    device: str,
    steps: int,
    workers: Optional[int],
) -> Path:
    """Write ``<work>/<name>.yaml`` and run the ``train`` and ``export`` stages.

    The config is a complete SNOAR training config, so the run can be
    repeated or edited as a recipe config.

    Args:
        name: Experiment name; the run goes to ``<work>/exp/<name>``.
        work: Working directory.
        out_dir: Directory the ``export`` stage writes the model to.
        model: The ``model`` section (``SNOARModel`` arguments).
        data: ``{"train": entry, "valid": entry}`` dataset entries.
        defaults: The CLI defaults (:func:`load_cli_defaults`).
        device: ``auto``, ``cpu`` or ``cuda``.
        steps: Optimizer steps (``trainer.max_steps``).
        workers: Data loader workers; ``None`` uses the defaults.

    Returns:
        ``out_dir``.

    Raises:
        SNOARCommandError: If ``device`` is ``cuda`` but no GPU is available.

    Examples:
        >>> run_training("adapt", Path("out/work"), Path("out"), model, data,
        ...              load_cli_defaults(), "auto", 20000, None)  # doctest: +SKIP
        PosixPath('out')
    """
    from espnet3.systems.launch import launch
    from espnet3.systems.snoar.system import SNOARSystem

    num_workers = int(defaults.num_workers if workers is None else workers)
    config = {
        "exp_tag": name,
        "recipe_dir": str(work),
        "data_dir": str(work),
        "exp_dir": str(work / "exp" / name),
        "fs": int(defaults.fs),
        "dataset": {"train": [data["train"]], "valid": [data["valid"]]},
        "model": model,
        "trainer": _build_trainer_overrides(device, steps),
        "dataloader": {
            "train": {
                "batch_size": int(defaults.batch_size),
                "num_workers": num_workers,
            },
            "valid": {
                "batch_size": int(defaults.batch_size),
                "num_workers": min(num_workers, 4),
            },
        },
        "export": {
            "checkpoint": str(work / "exp" / name / "last.ckpt"),
            "out_dir": str(out_dir),
        },
    }
    path = work / f"{name}.yaml"
    OmegaConf.save(OmegaConf.create(config), path)
    print(f"[snoar] {name}: {steps} steps, config {path}", file=sys.stderr)
    launch(
        SNOARSystem,
        argv=["--stages", "train", "export", "--training_config", str(path)],
    )
    return out_dir


def train_seed(mode: str, manifests, args, defaults, out_dir: Path) -> Path:
    """Train a label-free DNF or MixIT seed and export it to ``out_dir``.

    Args:
        mode: ``dnf`` or ``mixit``.
        manifests: ``{"train": path, "valid": path}`` from
            :func:`write_recording_manifests`.
        args: Parsed command-line arguments (``output``, ``noise``, ``vad``,
            ``seed_steps``, ``device``, ``workers``).
        defaults: The CLI defaults (:func:`load_cli_defaults`).
        out_dir: Directory the seed is exported to.

    Returns:
        ``out_dir``.

    Raises:
        SNOARCommandError: If no noise-only audio is found.

    Examples:
        >>> train_seed("dnf", manifests, args, load_cli_defaults(),
        ...            Path("out/work/seed_dnf"))  # doctest: +SKIP
        PosixPath('out/work/seed_dnf')
    """
    work = Path(args.output) / "work"
    pool, level = write_noise_pool(
        args.noise,
        args.vad,
        manifests["train"],
        work,
        int(defaults.fs),
        defaults.harvest,
    )
    net = OmegaConf.to_container(defaults.net, resolve=True)
    net["separator_conf"]["n_srcs"] = 2 if mode == "dnf" else 3
    model = {
        "mode": mode,
        "net": net,
        "mix_consistency": "energy" if mode == "mixit" else None,
    }
    data = {
        "train": _build_data_entry(manifests["train"], defaults, True, pool, level),
        "valid": _build_data_entry(manifests["valid"], defaults, False, pool, level),
    }
    steps = args.seed_steps or int(defaults.seed_steps)
    return run_training(
        f"seed_{mode}",
        work,
        out_dir,
        model,
        data,
        defaults,
        args.device,
        steps,
        args.workers,
    )


# --------------------------------------------------------------------------- #
# Verbs
# --------------------------------------------------------------------------- #
def _prepare_run(args):
    defaults = load_cli_defaults()
    if args.fs:
        defaults.fs = int(args.fs)
    out = Path(args.output)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    manifests = write_recording_manifests(
        args.audio,
        work,
        int(defaults.fs),
        float(defaults.valid_fraction),
        int(defaults.valid_max),
    )
    return defaults, out, work, manifests


def _run_adapt(args) -> int:
    """Self-train a seed on the recordings with SNOAR and export the result."""
    defaults, out, work, manifests = _prepare_run(args)
    seed = args.seed or str(defaults.seed)
    if seed in ("dnf", "mixit"):
        seed = str(train_seed(seed, manifests, args, defaults, work / f"seed_{seed}"))
    elif args.noise or args.vad:
        print(
            "[snoar] --noise/--vad only matter for --seed dnf|mixit; ignored",
            file=sys.stderr,
        )
    steps = args.steps or int(defaults.adapt_steps)
    num_generations = int(defaults.n_generations)
    model = {
        "mode": "snoar",
        "init": seed,
        "n_generations": num_generations,
        "steps_per_generation": max(1, steps // num_generations),
    }
    data = {
        "train": _build_data_entry(manifests["train"], defaults, True),
        "valid": _build_data_entry(manifests["valid"], defaults, False),
    }
    run_training(
        "adapt", work, out, model, data, defaults, args.device, steps, args.workers
    )
    print(
        f"adapted model: {out}\n  espnet3 snoar enhance <noisy.wav> -o <out.wav> "
        f"--model {out}",
        file=sys.stderr,
    )
    return 0


def _run_seed(args) -> int:
    """Train a label-free DNF or MixIT seed and export it."""
    defaults, out, work, manifests = _prepare_run(args)
    train_seed(args.mode, manifests, args, defaults, out)
    print(
        f"seed model: {out}\n  espnet3 snoar adapt <recordings> -o <dir> "
        f"--seed {out}",
        file=sys.stderr,
    )
    return 0


def build_enhance_config(
    manifest: Path,
    model_dir: str,
    work: Path,
    fs: int,
    device: Optional[str] = None,
    chunk_seconds: Optional[float] = 20.0,
    parallel: Optional[Dict] = None,
):
    """Return the inference config ``espnet3 snoar enhance`` runs.

    The config is the one the ``infer`` stage of a SNOAR recipe reads, with
    the recordings of ``manifest`` as its only test set (``enhance``), so the
    same runner and provider do the work and ``parallel`` spreads it over
    several GPUs or cluster jobs.

    Args:
        manifest: Recording manifest (``describe_recordings`` rows).
        model_dir: Exported model directory or ESPnet2 model tag.
        work: Directory the runner writes its outputs to.
        fs: Sampling rate of the model and the recordings.
        device: Torch device of every worker; ``None`` picks the worker's
            GPU when there is one, else the CPU.
        chunk_seconds: See :class:`~espnet3.systems.snoar.inference.SNOAREnhancer`.
        parallel: An ``espnet3.parallel`` config (``env``, ``n_workers``,
            ``options``); ``None`` runs in this process.

    Returns:
        The config as an OmegaConf ``DictConfig``.

    Examples:
        >>> config = build_enhance_config(
        ...     Path("m.jsonl"), "exp/export", Path("work"), 16000,
        ...     parallel={"env": "local_gpu", "n_workers": 2})
        >>> config.parallel.n_workers
        2
    """
    config = {
        "inference_dir": str(work),
        "device": device,
        "dataset": {
            "_target_": "espnet3.components.data.data_organizer.DataOrganizer",
            "_recursive_": False,
            "test": [
                {
                    "name": "enhance",
                    "data_src": f"{NOISY}.UtteranceDataset",
                    "data_src_args": {"manifest": str(manifest), "fs": fs},
                }
            ],
        },
        "parallel": parallel,
        "model": {
            "_target_": "espnet3.systems.snoar.inference.SNOAREnhancer",
            "model_dir": model_dir,
            "chunk_seconds": chunk_seconds,
            "fs": fs,
        },
        "input_key": "speech",
        "batch_size": None,
        "contract": {
            "inputs": {
                "speech": {
                    "kind": "audio",
                    "sample_rate": fs,
                    "channels": 1,
                    "normalize": ["first_channel"],
                }
            },
            "outputs": {"enhanced": {"kind": "audio", "sample_rate": fs}},
        },
        "output_artifacts": {"enhanced": {"type": "wav", "sample_rate": fs}},
        "provider": {
            "_target_": "espnet3.systems.base.inference_provider.InferenceProvider"
        },
        "runner": {"_target_": "espnet3.systems.snoar.inference.SNOARInferenceRunner"},
    }
    return OmegaConf.create(config)


def _read_parallel_config(path: Optional[str]) -> Optional[Dict]:
    """Read ``--parallel``: a YAML file holding a ``parallel`` section or one."""
    if path is None:
        return None
    if not Path(path).is_file():
        raise SNOARCommandError(f"--parallel {path}: no such file")
    loaded = OmegaConf.to_container(OmegaConf.load(path), resolve=True) or {}
    parallel = loaded.get("parallel", loaded)
    if not isinstance(parallel, dict) or "env" not in parallel:
        raise SNOARCommandError(
            f"--parallel {path}: expected an espnet3.parallel config with `env` "
            "and `n_workers` (e.g. env: local_gpu, n_workers: 4)"
        )
    return parallel


def _run_enhance(args) -> int:
    """Enhance one file, or every audio file of a directory or list."""
    import shutil

    import soundfile as sf

    from espnet3.systems.base.inference import infer
    from espnet3.systems.snoar.src.backbone import read_sidecar, resolve_model_dir
    from espnet3.systems.snoar.src.data.manifest import (
        describe_recordings,
        list_audio,
        write_manifest,
    )

    src = Path(args.input)
    try:
        files = list_audio(src)
    except FileNotFoundError as e:
        raise SNOARCommandError(str(e)) from e
    # Without --parallel, one worker thread in this process: a worker process
    # would take longer to start and stop than a few files take to enhance.
    parallel = _read_parallel_config(args.parallel) or {
        "env": "local",
        "n_workers": 1,
        "options": {"processes": False},
    }
    model_dir = resolve_model_dir(args.model)
    meta = read_sidecar(model_dir) if Path(model_dir).is_dir() else {}
    fs = int(meta.get("fs", load_cli_defaults().fs))
    # Index ids: a file name may hold spaces, which an SCP line cannot.
    rows = describe_recordings(files, ids=[f"{i:08d}" for i in range(len(files))])
    for f, row in zip(files, rows):
        if int(row["sample_rate"]) != fs:
            raise SNOARCommandError(
                f"{f} is {row['sample_rate']} Hz; the model expects {fs} Hz"
            )

    dst = Path(args.output)
    single = src.is_file() and dst.suffix.lower() in (".wav", ".flac")
    work = (dst.parent if single else dst) / ".snoar_enhance"
    if work.exists():  # left by an interrupted run; holds no results
        shutil.rmtree(work)
    write_manifest(rows, work / "manifest.jsonl")
    config = build_enhance_config(
        work / "manifest.jsonl",
        model_dir,
        work,
        fs,
        device=None if args.device == "auto" else args.device,
        chunk_seconds=args.chunk_seconds,
        parallel=parallel,
    )
    infer(config)

    enhanced = {}
    with open(work / "enhance" / "enhanced.scp", encoding="utf-8") as f:
        for line in f:
            utt_id, path = line.rstrip("\n").split(maxsplit=1)
            enhanced[utt_id] = Path(path)
    for f, row in zip(files, rows):
        target = (
            dst
            if single
            else dst / Path(f).relative_to(src if src.is_dir() else Path(f).parent)
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".wav":
            shutil.move(str(enhanced[row["id"]]), str(target))
        else:
            y, rate = sf.read(str(enhanced[row["id"]]), dtype="float32")
            sf.write(str(target), y, rate)
        print(f"wrote {target}", file=sys.stderr)
    shutil.rmtree(work)
    return 0


def _run_harvest(args) -> int:
    """Write a noise pool from the speech-free gaps of the recordings."""
    from espnet3.systems.snoar.src.data.manifest import (
        describe_recordings,
        list_audio,
        write_manifest,
    )
    from espnet3.systems.snoar.src.data.vad import harvest_noise

    defaults = load_cli_defaults()
    try:
        rows = describe_recordings(list_audio(args.audio))
    except FileNotFoundError as e:
        raise SNOARCommandError(str(e)) from e
    pool = harvest_noise(
        rows,
        vad=args.vad,
        fs=int(args.fs or defaults.fs),
        margin=args.margin,
        min_gap=args.min_gap,
    )
    n = write_manifest(pool, args.output)
    print(f"wrote {n} noise regions to {args.output}", file=sys.stderr)
    return 0


def _run_manifest(args) -> int:
    """List recordings as a JSONL manifest."""
    from espnet3.systems.snoar.src.data.manifest import (
        describe_recordings,
        list_audio,
        write_manifest,
    )

    try:
        rows = describe_recordings(list_audio(args.audio))
    except FileNotFoundError as e:
        raise SNOARCommandError(str(e)) from e
    n = write_manifest(rows, args.output)
    print(f"wrote {n} recordings to {args.output}", file=sys.stderr)
    return 0


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def _add_training_args(p) -> None:
    p.add_argument("audio", help="noisy recordings: a directory, a list file or a file")
    p.add_argument("-o", "--output", required=True, help="output model directory")
    p.add_argument(
        "--noise",
        help="noise-only audio (dir/list) or a pool .jsonl, " "for a DNF/MixIT seed",
    )
    p.add_argument(
        "--vad",
        help="speech labels (.rttm or Kaldi segments) whose "
        "gaps give the noise pool; default: an energy VAD",
    )
    p.add_argument("--seed-steps", type=int, help="steps of a DNF/MixIT seed run")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--workers", type=int, help="data loader workers")
    p.add_argument("--fs", type=int, help="sampling rate (default 16000)")


def add_arguments(sub) -> argparse.ArgumentParser:
    """Add the ``snoar`` command group to the ``espnet3`` subparsers.

    Args:
        sub: The ``espnet3`` command's ``argparse`` subparsers object.

    Returns:
        The ``snoar`` parser.

    Examples:
        >>> parser = argparse.ArgumentParser(prog="espnet3")
        >>> _ = add_arguments(parser.add_subparsers(dest="command"))
        >>> parser.parse_args(["snoar", "manifest", "wav/", "-o", "m.jsonl"]).audio
        'wav/'
    """
    p = sub.add_parser(
        "snoar",
        help="adapt a speech enhancer to unlabelled noisy audio",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    verbs = p.add_subparsers(dest="snoar_command", required=True)

    a = verbs.add_parser("adapt", help="self-train a seed on the recordings (SNOAR)")
    _add_training_args(a)
    a.add_argument(
        "--seed",
        help="seed: an ESPnet2 enhancement tag, an exported "
        "directory, or dnf|mixit to train one first (default: the "
        "URGENT 2025 TF-GridNet)",
    )
    a.add_argument("--steps", type=int, help="SNOAR optimizer steps")
    a.set_defaults(func=_run_adapt)

    s = verbs.add_parser("seed", help="train a label-free DNF or MixIT seed")
    s.add_argument("mode", choices=("dnf", "mixit"))
    _add_training_args(s)
    s.set_defaults(func=_run_seed)

    e = verbs.add_parser("enhance", help="enhance audio with an adapted model")
    e.add_argument("input", help="a noisy file or a directory of them")
    e.add_argument("-o", "--output", required=True, help="output file or directory")
    e.add_argument("--model", required=True, help="adapted/exported model directory")
    e.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    e.add_argument(
        "--chunk-seconds",
        type=float,
        default=20.0,
        help="longest piece processed at once (overlap-added)",
    )
    e.add_argument(
        "--parallel",
        help="YAML espnet3.parallel config (env, n_workers, options) to spread "
        "the files over GPUs or cluster jobs, e.g. env: local_gpu, n_workers: 4",
    )
    e.set_defaults(func=_run_enhance)

    h = verbs.add_parser("harvest", help="write a noise pool from VAD gaps")
    h.add_argument("audio")
    h.add_argument("-o", "--output", required=True, help="noise pool .jsonl")
    h.add_argument("--vad", default="energy", help="energy, or a .rttm/segments file")
    h.add_argument("--margin", type=float, default=0.1)
    h.add_argument("--min-gap", type=float, default=0.3)
    h.add_argument("--fs", type=int)
    h.set_defaults(func=_run_harvest)

    m = verbs.add_parser("manifest", help="list recordings as a JSONL manifest")
    m.add_argument("audio")
    m.add_argument("-o", "--output", required=True)
    m.set_defaults(func=_run_manifest)
    return p
