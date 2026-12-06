import pytest
import torch
from omegaconf import OmegaConf

from espnet3.systems.snoar.src.backbone import save_net
from espnet3.systems.snoar.src.model import SNOARModel
from espnet3.systems.snoar.src.seed import load_seed

from ..conftest import tiny_net


def _same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))


def test_load_seed_from_an_exported_directory(tmp_path):
    seed = SNOARModel("dnf", net=tiny_net(2))
    save_net(seed.get_inference_net(), tmp_path / "seed", {"readout": "dnf", "x": 1})
    net, meta = load_seed(tmp_path / "seed", mix_consistency="energy", fs=8000)
    assert meta["readout"] == "dnf" and meta["x"] == 1
    assert net.num_outputs == 2 and net.training
    assert net.mix_consistency == "energy" and net.fs == 8000
    assert _same_weights(net, seed.net)


def _training_checkpoint(tmp_path, mode="dnf", slots=2):
    model = SNOARModel(mode, net=tiny_net(slots))
    ckpt = tmp_path / "last.ckpt"
    torch.save(
        {"state_dict": {"model." + k: v for k, v in model.state_dict().items()}}, ckpt
    )
    config = tmp_path / "training.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "recipe_dir": str(tmp_path),
                "model": {"mode": mode, "net": tiny_net(slots)},
            }
        ),
        config,
    )
    return model, ckpt, config


def test_load_seed_from_a_checkpoint_and_its_config(tmp_path):
    model, ckpt, config = _training_checkpoint(tmp_path)
    net, meta = load_seed(ckpt, config=config)
    assert meta["readout"] == "dnf" and meta["mode"] == "dnf"
    assert meta["checkpoint"] == str(ckpt) and meta["fs"] == 16000
    assert net.training and all(p.requires_grad for p in net.parameters())
    assert _same_weights(net, model.net)
    # a loaded DictConfig works too
    net2, _ = load_seed(
        ckpt, config=OmegaConf.create({"model": {"mode": "dnf", "net": tiny_net(2)}})
    )
    assert _same_weights(net2, model.net)


def test_load_seed_rejects_checkpoints_without_config_and_other_files(tmp_path):
    _, ckpt, _ = _training_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="init_config"):
        load_seed(ckpt)
    other = tmp_path / "notes.txt"
    other.write_text("not a model")
    with pytest.raises(ValueError, match="not a checkpoint"):
        load_seed(other)


def test_snoar_model_starts_from_a_checkpoint(tmp_path):
    _, ckpt, config = _training_checkpoint(tmp_path)
    m = SNOARModel("snoar", init=str(ckpt), init_config=str(config), bank_size=8)
    assert m.readout == "dnf" and m.teacher is not None


def test_seed_modes_use_their_own_readout_snoar_keeps_the_seed(tmp_path):
    seed = SNOARModel("supervised", net=tiny_net(2))
    save_net(seed.get_inference_net(), tmp_path / "seed", {"readout": "raw"})
    dnf = SNOARModel("dnf", init=str(tmp_path / "seed"))
    assert dnf.readout == "dnf" and dnf.teacher is None
    loss, _, _ = dnf(speech_mix=torch.randn(2, 2000), noise2=torch.randn(2, 2000))
    assert torch.isfinite(loss)
    snoar = SNOARModel("snoar", init=str(tmp_path / "seed"), bank_size=8)
    assert snoar.readout == "raw"
    with pytest.raises(ValueError, match="needs 3 output slot"):
        SNOARModel("mixit", init=str(tmp_path / "seed"))
