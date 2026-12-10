from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from omegaconf import OmegaConf

import espnet3.systems.launch
from espnet3.bin.main import main
from espnet3.bin.snoar.command import (
    SNOARCommandError,
    _read_parallel_config,
    build_enhance_config,
    write_noise_pool,
)
from espnet3.systems.snoar.src.backbone import save_net
from espnet3.systems.snoar.src.data.manifest import (
    describe_recordings,
    list_audio,
    read_manifest,
    write_manifest,
)
from espnet3.systems.snoar.src.model import SNOARModel
from test.espnet3.systems.snoar.conftest import tiny_net


def test_enhance_harvest_manifest(wav_dir, tmp_path):
    model = SNOARModel("dnf", net=tiny_net(2))
    save_net(model.get_inference_net(), tmp_path / "m", {"readout": "dnf", "fs": 16000})
    assert (
        main(
            [
                "snoar",
                "enhance",
                str(wav_dir / "rec0.wav"),
                "-o",
                str(tmp_path / "o.wav"),
                "--model",
                str(tmp_path / "m"),
                "--device",
                "cpu",
                "--chunk-seconds",
                "0.5",
            ]
        )
        == 0
    )
    y, fs = sf.read(tmp_path / "o.wav")
    assert fs == 16000 and len(y) == 24000 and np.isfinite(y).all()
    assert (
        main(
            [
                "snoar",
                "enhance",
                str(wav_dir),
                "-o",
                str(tmp_path / "dir"),
                "--model",
                str(tmp_path / "m"),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert len(list((tmp_path / "dir").glob("*.wav"))) == 3
    assert (
        main(["snoar", "harvest", str(wav_dir), "-o", str(tmp_path / "pool.jsonl")])
        == 0
    )
    assert read_manifest(tmp_path / "pool.jsonl")
    assert (
        main(["snoar", "manifest", str(wav_dir), "-o", str(tmp_path / "rec.jsonl")])
        == 0
    )
    assert len(read_manifest(tmp_path / "rec.jsonl")) == 3


def test_errors_are_reported_without_traceback(tmp_path, capsys):
    assert (
        main(["snoar", "adapt", str(tmp_path / "none"), "-o", str(tmp_path / "o")]) == 1
    )
    assert "no such file or directory" in capsys.readouterr().err
    sf.write(tmp_path / "x8k.wav", np.zeros(8000, np.float32), 8000)
    assert (
        main(["snoar", "adapt", str(tmp_path / "x8k.wav"), "-o", str(tmp_path / "o")])
        == 1
    )
    assert "not 16000 Hz" in capsys.readouterr().err


@pytest.fixture
def launches(monkeypatch):
    """Replace the training launch: record argv and the written config."""
    calls = []

    def fake_launch(system_cls, argv):
        assert system_cls.__name__ == "SNOARSystem"
        config = argv[argv.index("--training_config") + 1]
        calls.append({"argv": argv, "config": OmegaConf.load(config)})

    monkeypatch.setattr(espnet3.systems.launch, "launch", fake_launch)
    return calls


def _noise_dir(tmp_path):
    d = tmp_path / "noise"
    d.mkdir()
    for i in range(2):
        x = 0.05 * np.random.default_rng(i).standard_normal(16000)
        sf.write(d / f"n{i}.wav", x.astype(np.float32), 16000)
    return d


@pytest.mark.parametrize("mode,slots", [("dnf", 2), ("mixit", 3)])
def test_seed_command_writes_and_runs_a_seed_config(
    wav_dir, tmp_path, launches, mode, slots
):
    out = tmp_path / "seed"
    argv = ["snoar", "seed", mode, str(wav_dir), "-o", str(out)]
    argv += ["--device", "cpu", "--seed-steps", "7", "--workers", "0"]
    assert main(argv) == 0
    ((call,),) = [launches]
    work = out / "work"
    config_path = str(work / f"seed_{mode}.yaml")
    assert call["argv"] == ["--stages", "train", "export"] + [
        "--training_config",
        config_path,
    ]
    cfg = call["config"]
    assert cfg.exp_tag == f"seed_{mode}" and cfg.model.mode == mode
    assert cfg.model.net.separator_conf.n_srcs == slots
    assert cfg.model.mix_consistency == ("energy" if mode == "mixit" else None)
    for split in ("train", "valid"):
        args = cfg.dataset[split][0].data_src_args
        assert cfg.dataset[split][0].data_src == "espnet3.systems.snoar.src.data.noisy"
        assert args.noise_pool == str(work / "manifest" / "noise.jsonl")
        assert args.noise_level == "native"  # gaps harvested by the energy VAD
    assert cfg.dataset.valid[0].data_src_args.deterministic
    assert cfg.trainer.max_steps == 7 and cfg.trainer.accelerator == "cpu"
    assert cfg.dataloader.train.num_workers == 0
    assert cfg.export.out_dir == str(out)
    assert cfg.export.checkpoint == str(work / "exp" / f"seed_{mode}" / "last.ckpt")


def test_adapt_trains_a_dnf_seed_first(wav_dir, tmp_path, launches, capsys):
    out = tmp_path / "adapted"
    noise = _noise_dir(tmp_path)
    argv = ["snoar", "adapt", str(wav_dir), "-o", str(out), "--seed", "dnf"]
    argv += ["--noise", str(noise), "--seed-steps", "5", "--steps", "32"]
    assert main(argv + ["--device", "cpu"]) == 0
    seed, adapt = (c["config"] for c in launches)
    work = out / "work"
    assert seed.model.mode == "dnf" and seed.trainer.max_steps == 5
    assert seed.export.out_dir == str(work / "seed_dnf")
    args = seed.dataset.train[0].data_src_args
    assert args.noise_level == "snr" and list(args.noise_snr) == [0.0, 10.0]
    pool = [r["audio"] for r in read_manifest(args.noise_pool)]
    assert sorted(Path(p).name for p in pool) == ["n0.wav", "n1.wav"]
    assert adapt.model.mode == "snoar" and adapt.model.init == str(work / "seed_dnf")
    assert adapt.model.n_generations == 16 and adapt.model.steps_per_generation == 2
    assert adapt.trainer.max_steps == 32 and adapt.export.out_dir == str(out)
    assert "noise_pool" not in adapt.dataset.train[0].data_src_args
    assert f"--model {out}" in capsys.readouterr().err


def test_adapt_from_a_ready_seed_directory(wav_dir, tmp_path, launches, capsys):
    seed_dir = tmp_path / "seed"
    model = SNOARModel("dnf", net=tiny_net(2))
    save_net(model.get_inference_net(), seed_dir, {"readout": "dnf"})
    out = tmp_path / "adapted"
    argv = ["snoar", "adapt", str(wav_dir), "-o", str(out), "--seed", str(seed_dir)]
    assert main(argv + ["--vad", "x.rttm", "--device", "cpu"]) == 0
    ((call,),) = [launches]
    cfg = call["config"]
    assert cfg.exp_tag == "adapt" and cfg.model.init == str(seed_dir)
    assert cfg.trainer.max_steps == 20000 and cfg.model.steps_per_generation == 1250
    train = read_manifest(cfg.dataset.train[0].data_src_args.manifest)
    valid = read_manifest(cfg.dataset.valid[0].data_src_args.manifest)
    assert len(train) + len(valid) == 3 and not {r["id"] for r in train} & {
        r["id"] for r in valid
    }
    assert "--noise/--vad only matter for --seed dnf|mixit" in capsys.readouterr().err


def test_cuda_without_gpu_is_a_user_error(
    wav_dir, tmp_path, launches, monkeypatch, capsys
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    argv = ["snoar", "adapt", str(wav_dir), "-o", str(tmp_path / "o")]
    assert main(argv + ["--seed", str(tmp_path), "--device", "cuda"]) == 1
    assert "--device cuda was given but no GPU is available" in capsys.readouterr().err
    assert launches == []


HARVEST = OmegaConf.create({"margin": 0.1, "min_gap": 0.3})


def _train_manifest(wav_dir, work):
    rows = describe_recordings(list_audio(wav_dir))
    path = work / "manifest" / "train.jsonl"
    write_manifest(rows, path)
    return path


def test_write_noise_pool_sources(wav_dir, tmp_path, capsys):
    work = tmp_path / "work"
    train = _train_manifest(wav_dir, work)
    ready = tmp_path / "pool.jsonl"
    assert write_noise_pool(str(ready), None, train, work, 16000, HARVEST) == (
        ready,
        "native",
    )
    pool, level = write_noise_pool(
        str(_noise_dir(tmp_path)), None, train, work, 16000, HARVEST
    )
    assert level == "snr" and pool == work / "manifest" / "noise.jsonl"
    rows = read_manifest(pool)
    assert len(rows) == 2 and all(r["start"] == 0 and r["end"] is None for r in rows)
    pool, level = write_noise_pool(None, None, train, work, 16000, HARVEST)
    assert level == "native"
    rows = read_manifest(pool)
    assert {r["group"] for r in rows} == {"rec0", "rec1", "rec2"}
    assert all(r["end"] - r["start"] >= int(0.3 * 16000) for r in rows)
    assert "(energy VAD)" in capsys.readouterr().err


def test_write_noise_pool_errors(wav_dir, tmp_path):
    work = tmp_path / "work"
    train = _train_manifest(wav_dir, work)
    long_gaps = OmegaConf.create({"margin": 0.1, "min_gap": 5.0})
    with pytest.raises(SNOARCommandError, match="no speech-free gap of at least 5.0"):
        write_noise_pool(None, None, train, work, 16000, long_gaps)
    with pytest.raises(SNOARCommandError, match="no such file or directory"):
        write_noise_pool(str(tmp_path / "none"), None, train, work, 16000, HARVEST)


def test_enhance_parallel_config(tmp_path):
    assert _read_parallel_config(None) is None
    (tmp_path / "p.yaml").write_text("parallel:\n  env: local_gpu\n  n_workers: 4\n")
    parallel = _read_parallel_config(str(tmp_path / "p.yaml"))
    assert parallel == {"env": "local_gpu", "n_workers": 4}
    (tmp_path / "bare.yaml").write_text("env: pbs\nn_workers: 2\n")
    assert _read_parallel_config(str(tmp_path / "bare.yaml"))["env"] == "pbs"
    (tmp_path / "bad.yaml").write_text("n_workers: 2\n")
    with pytest.raises(SNOARCommandError, match="env"):
        _read_parallel_config(str(tmp_path / "bad.yaml"))
    with pytest.raises(SNOARCommandError, match="no such file"):
        _read_parallel_config(str(tmp_path / "none.yaml"))
    config = build_enhance_config(
        tmp_path / "m.jsonl", "exp/export", tmp_path / "w", 16000, parallel=parallel
    )
    assert config.parallel.n_workers == 4 and config.device is None
    assert config.dataset.test[0].data_src_args.manifest == str(tmp_path / "m.jsonl")
    assert config.runner._target_.endswith("SNOARInferenceRunner")
