"""CPU tests for the hybrid Muon/AdamW optimizer."""

import logging

import lightning
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from espnet2.schedulers.warmup_lr import WarmupLR
from espnet3.components.modeling.lightning_module import ESPnetLightningModule
from espnet3.systems.esp2_asr.src.optimizers.muon_adamw import (
    MuonAdamW,
    partition_parameters,
)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)
        self.conv = nn.Conv1d(8, 8, 3, groups=8)
        self.pos_bias_u = nn.Parameter(torch.zeros(2, 4))


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.encoder = nn.Module()
        self.encoder.encoders = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(8, 16)

    def forward(self, x):
        h = self.embed(x)
        for b in self.encoder.encoders:
            h = b.norm(b.linear(h)) + b.pos_bias_u.sum()
        return self.head(h).logsumexp(-1).mean()


EXC = ["head"]
HIDDEN = {f"encoder.encoders.{i}.linear.weight" for i in range(2)}


def test_partition_is_exhaustive_and_disjoint():
    model = Toy()
    muon, adamw = partition_parameters(model, EXC)
    m, a = {n for n, _ in muon}, {n for n, _ in adamw}
    assert not m & a
    assert m | a == {n for n, _ in model.named_parameters()}
    assert m == HIDDEN
    for n in ("embed.weight", "head.weight", "head.bias"):
        assert n in a
    assert "encoder.encoders.0.pos_bias_u" in a  # 2D but not a Linear weight


def test_every_linear_goes_to_muon_without_exclusions():
    muon, _ = partition_parameters(Toy())
    assert {n for n, _ in muon} == HIDDEN | {"head.weight"}


@pytest.mark.parametrize("path", ["encoder", "encoders.0", "linear"])
def test_exclusion_path_covers_submodules_and_suffixes(path):
    muon, _ = partition_parameters(Toy(), [path])
    assert "encoder.encoders.0.linear.weight" not in {n for n, _ in muon}


@pytest.mark.parametrize("path", ["decoder.output_layer", "embed", "hea"])
def test_exclusion_that_covers_no_linear_is_rejected(path):
    with pytest.raises(ValueError, match="no torch.nn.Linear"):
        partition_parameters(Toy(), [path])


def test_frozen_params_ignored():
    model = Toy()
    model.encoder.encoders[0].linear.weight.requires_grad_(False)
    muon, adamw = partition_parameters(model, EXC)
    names = {n for n, _ in muon} | {n for n, _ in adamw}
    assert "encoder.encoders.0.linear.weight" not in names


def test_tied_weight_is_updated_once():
    model = Toy()
    model.head.weight = model.embed.weight
    muon, adamw = partition_parameters(model, EXC)
    pairs = muon + adamw
    assert len({id(p) for _, p in pairs}) == len(pairs)


def test_requires_model():
    with pytest.raises(TypeError, match="pass_model"):
        MuonAdamW(Toy().parameters())


def _opt(model, **kw):
    return MuonAdamW(model, muon_exclude_modules=EXC, **kw)


def test_step_updates_both_sets_and_scheduler_drives_both():
    torch.manual_seed(0)
    model = Toy()
    opt = _opt(model, lr=1e-2)
    sched = WarmupLR(opt, warmup_steps=4)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    for _ in range(2):
        opt.zero_grad()
        model(torch.randint(0, 16, (3, 5))).backward()
        opt.step()
        sched.step()
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert set(opt.muon_names) <= changed
    assert {"embed.weight", "head.weight"} <= changed
    lrs = {g["optimizer_name"]: g["lr"] for g in opt.param_groups}
    assert lrs["muon"] == pytest.approx(lrs["adamw"])
    assert lrs["muon"] < 1e-2  # warmup is applied to the Muon group as well


def test_muon_lr_scale():
    opt = _opt(Toy(), lr=1e-2, muon_lr_scale=0.5)
    lrs = {g["optimizer_name"]: g["lr"] for g in opt.param_groups}
    assert lrs == {"muon": pytest.approx(5e-3), "adamw": pytest.approx(1e-2)}


def test_state_dict_roundtrip():
    torch.manual_seed(0)
    model = Toy()
    opt = _opt(model, lr=1e-2)
    model(torch.randint(0, 16, (3, 5))).backward()
    opt.step()
    sd = opt.state_dict()
    opt2 = _opt(model, lr=1e-2)
    opt2.load_state_dict(sd)
    for tag in ("muon", "adamw"):
        a, b = sd[tag]["state"], getattr(opt2, tag).state_dict()["state"]
        assert a.keys() == b.keys()
        for k in a:
            for kk, v in a[k].items():
                assert torch.equal(torch.as_tensor(v), torch.as_tensor(b[k][kk]))
    assert len(opt2.param_groups) == len(opt.param_groups)


def test_load_state_dict_rejects_a_different_partition():
    saved = _opt(Toy()).state_dict()
    other = MuonAdamW(Toy(), muon_exclude_modules=["encoder", "head"])
    with pytest.raises(ValueError, match="mismatch for 'muon'"):
        other.load_state_dict(saved)


def test_step_evaluates_the_closure_once_and_returns_its_loss():
    model = Toy()
    opt = _opt(model)
    calls = []

    def closure():
        calls.append(1)
        loss = model(torch.randint(0, 16, (3, 5)))
        loss.backward()
        return loss

    assert opt.step(closure) is not None
    assert calls == [1]


def test_lightning_single_path_passes_the_model():
    class Wrapped(Toy):
        def forward(self, **batch):  # pragma: no cover - not trained here
            raise NotImplementedError

    cfg = OmegaConf.create(
        {
            "num_device": 1,
            "dataset": {
                "_target_": "espnet3.components.data.data_organizer.DataOrganizer",
                "train": [{"name": "t", "data_src": "dummy/asr"}],
                "valid": [{"name": "v", "data_src": "dummy/asr"}],
            },
            "dataloader": {
                "collate_fn": {
                    "_target_": "espnet2.train.collate_fn.CommonCollateFn",
                    "int_pad_value": -1,
                },
                "train": {
                    "batch_size": 2,
                    "shuffle": False,
                    "drop_last": False,
                    "iter_factory": None,
                    "num_workers": 0,
                },
                "valid": {
                    "batch_size": 2,
                    "shuffle": False,
                    "drop_last": False,
                    "iter_factory": None,
                    "num_workers": 0,
                },
            },
            "optimizer": {
                "_target_": (
                    "espnet3.systems.esp2_asr.src.optimizers.muon_adamw.MuonAdamW"
                ),
                "pass_model": True,
                "lr": 1e-3,
                "muon_exclude_modules": ["head"],
            },
            "scheduler": {
                "_target_": "espnet2.schedulers.warmup_lr.WarmupLR",
                "warmup_steps": 10,
            },
        }
    )
    from espnet3.components.data import data_organizer as dom

    mp = pytest.MonkeyPatch()
    mp.setattr(
        dom, "instantiate_dataset_reference", lambda c, recipe_dir=None: [{"x": 0}]
    )
    try:
        module = ESPnetLightningModule(Wrapped(), cfg)
        out = module.configure_optimizers()
    finally:
        mp.undo()
    opt = out["optimizer"]
    assert isinstance(opt, MuonAdamW)
    # names are prefixed with the Lightning wrapper's "model." attribute
    assert all(n.startswith("model.encoder.encoders.") for n in opt.muon_names)
    assert len(opt.muon_names) == 2
    total = len(list(module.model.parameters()))
    assert len(opt.muon_names) + len(opt.adamw_names) == total


def test_step_hooks_run():
    model = Toy()
    opt = _opt(model)
    calls = []
    opt.register_step_post_hook(lambda *args: calls.append(1))
    model(torch.randint(0, 16, (3, 5))).backward()
    opt.step()
    assert calls == [1]


def test_add_param_group_after_construction_is_refused():
    opt = _opt(Toy())
    with pytest.raises(NotImplementedError, match="add_param_group"):
        opt.add_param_group({"params": [nn.Parameter(torch.zeros(2, 2))]})


def test_warns_when_no_parameter_goes_to_muon(caplog):
    with caplog.at_level(logging.WARNING):
        opt = MuonAdamW(Toy(), muon_exclude_modules=["encoder", "head"])
    assert "no trainable torch.nn.Linear" in caplog.text
    assert not opt.muon_names


class _Resumable(lightning.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = Toy()

    def training_step(self, batch, batch_idx):
        return self.net(batch)

    def configure_optimizers(self):
        opt = MuonAdamW(self, lr=1e-2, muon_exclude_modules=EXC)
        sched = WarmupLR(opt, warmup_steps=4)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "step"},
        }


def _fit(steps, ckpt_path=None, save_path=None):
    torch.manual_seed(0)
    module = _Resumable()
    # the same batch every step, so a resumed run sees the same data
    batch = torch.arange(15).reshape(3, 5)
    loader = torch.utils.data.DataLoader([batch] * 8, batch_size=None)
    trainer = lightning.Trainer(
        max_steps=steps,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, loader, ckpt_path=ckpt_path, weights_only=False)
    if save_path:
        trainer.save_checkpoint(save_path)
    return module, trainer.optimizers[0]


def test_resume_from_a_lightning_checkpoint_matches_an_unbroken_run(tmp_path):
    full, full_opt = _fit(6)
    _fit(3, save_path=tmp_path / "step3.ckpt")
    resumed, resumed_opt = _fit(6, ckpt_path=tmp_path / "step3.ckpt")
    for a, b in zip(full.parameters(), resumed.parameters()):
        torch.testing.assert_close(a, b)
    assert [g["lr"] for g in resumed_opt.param_groups] == [
        g["lr"] for g in full_opt.param_groups
    ]
