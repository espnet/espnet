"""Train, save, load, resume and train again with each kind of adapter."""

import copy

import pytest
import torch

from espnet2.layers.create_adapter import create_adapter
from espnet2.layers.lora import LoRALayer, lora_state_dict
from espnet2.main_funcs.average_nbest_models import average_nbest_models
from espnet2.torch_utils.load_pretrained_model import load_pretrained_model
from espnet2.train.reporter import Reporter
from espnet2.train.trainer import Trainer

CONFS = {
    "lora": {"rank": 2, "alpha": 4},
    "dora": {"rank": 2, "alpha": 4},
    "pissa": {"rank": 2, "alpha": 4},
    "svft": {"rank": 0, "alpha": 0, "off_diag": 1},
    "ssvd": {"rank": 0, "alpha": 0, "rotation_ratio": 0.5},
}
X = torch.randn(16, 5, generator=torch.Generator().manual_seed(0))
all_types = pytest.mark.parametrize("adapter_type", CONFS)
all_strategies = pytest.mark.parametrize(
    "strategy", ["all", "adapter_only", "required_grad_only"]
)


class Model(torch.nn.Module):
    """``tall`` and ``wide`` are adapted, ``head`` is not."""

    def __init__(self):
        super().__init__()
        self.tall = torch.nn.Linear(5, 9)
        self.wide = torch.nn.Linear(9, 6, bias=False)
        self.head = torch.nn.Linear(6, 3)

    def forward(self, x):
        return self.head(torch.tanh(self.wide(torch.tanh(self.tall(x)))))


@pytest.fixture
def base(tmp_path):
    """Save a pretrained model and return its path."""
    torch.manual_seed(1)
    torch.save(Model().state_dict(), tmp_path / "base.pth")
    return tmp_path / "base.pth"


def build(adapter_type, *init_param, freeze=True, ignore_init_mismatch=False, **conf):
    """Create a model in the order of AbsTask: freeze, adapt, load init_param."""
    model = Model()  # random weights, different in each call
    if freeze:
        model.requires_grad_(False)
    conf = {**CONFS[adapter_type], "target_modules": ["tall", "wide"], **conf}
    create_adapter(model, "lora", {"adapter_type": adapter_type, **conf})
    for path in init_param:
        load_pretrained_model(str(path), model, ignore_init_mismatch)
    return model


def adam(model):
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 0.02)


def fit(model, optimizer=None, epochs=2):
    """Train, and validate in eval mode after each epoch, as Trainer does."""
    optimizer = optimizer or adam(model)
    for _ in range(epochs):
        model.train()
        for _ in range(3):
            optimizer.zero_grad()
            (model(X) - 1).square().mean().backward()
            optimizer.step()
        model.eval()
    return model


def save(model, path, strategy="all"):
    """Save the model as Trainer does with each ``save_strategy``."""
    state = lora_state_dict(model) if strategy == "adapter_only" else model.state_dict()
    if strategy == "required_grad_only":
        for name, p in model.named_parameters():
            if not p.requires_grad:
                state.pop(name)
    torch.save(state, path)
    return path


@torch.no_grad()
def assert_same_output(model, expected, modes=(False, True, False)):
    """Compare the outputs in eval mode and in train mode, back and forth."""
    for mode in modes:
        torch.testing.assert_close(model.train(mode)(X), expected, atol=1e-5, rtol=0)


@torch.no_grad()
def output(model):
    return model(X)


@all_types
def test_new_adapter_does_not_change_the_output(base, adapter_type):
    pretrained = Model()
    pretrained.load_state_dict(torch.load(base))
    assert_same_output(build(adapter_type, base), output(pretrained))
    assert_same_output(build(adapter_type, base), output(pretrained), (True, False))


@all_types
@pytest.mark.parametrize("freeze", [True, False])
def test_training_changes_only_the_trainable_parameters(base, adapter_type, freeze):
    pretrained = torch.load(base)
    model = build(adapter_type, base, freeze=freeze)
    model.train()
    output(model)
    adapter = {k: v.clone() for k, v in lora_state_dict(model).items()}
    fit(model).train()  # the pretrained weights are back in train mode

    params = dict(model.named_parameters())
    for name in ("tall.weight", "wide.weight"):
        # frozen even if freeze_param does not include the layer
        assert not params[name].requires_grad
        torch.testing.assert_close(
            params[name].detach(), pretrained[name], atol=1e-6, rtol=0
        )
    for name in ("tall.bias", "head.weight", "head.bias"):
        assert torch.equal(params[name], pretrained[name]) == freeze, name
    for name, value in lora_state_dict(model).items():
        # the parameters are trained, and the buffers stay
        assert torch.equal(value, adapter[name]) == (name not in params), name


@all_types
def test_pretrained_weight_does_not_drift(base, adapter_type):
    model = fit(build(adapter_type, base))
    expected = output(model)
    for _ in range(200):
        model.train()
        model.eval()
    assert_same_output(model, expected)
    weight = model.train().tall.weight
    torch.testing.assert_close(
        weight.data, torch.load(base)["tall.weight"], atol=1e-5, rtol=0
    )


@all_types
@all_strategies
def test_inference(base, tmp_path, adapter_type, strategy):
    trained = fit(build(adapter_type, base))
    path = save(trained, tmp_path / "model.pth", strategy)
    state = torch.load(path)
    assert ("tall.weight" in state) == (strategy == "all")

    model = build(adapter_type, base)
    for _ in range(2):  # loading again does not apply the adapter twice
        model.load_state_dict(state, strict=False)
        assert not model.tall.training
        assert_same_output(model, output(trained))
    # a model that already has another adapter
    other = fit(build(adapter_type, base), epochs=5)
    other.load_state_dict(state, strict=False)
    assert_same_output(other, output(trained))
    assert_same_output(copy.deepcopy(model), output(trained))


@all_types
@all_strategies
@pytest.mark.parametrize("save_mode", [True, False])
@pytest.mark.parametrize("load_mode", [True, False])
def test_mode_while_saving_and_loading(
    base, tmp_path, adapter_type, strategy, save_mode, load_mode
):
    trained = fit(build(adapter_type, base))
    path = save(trained.train(save_mode), tmp_path / "model.pth", strategy)
    model = build(adapter_type, base).train(load_mode)
    model.load_state_dict(torch.load(path), strict=False)
    assert model.tall.training == load_mode
    assert_same_output(model, output(trained), (load_mode, not load_mode, load_mode))


@all_types
@all_strategies
def test_resume_equals_training_without_a_stop(base, tmp_path, adapter_type, strategy):
    model = build(adapter_type, base)
    optimizer = adam(model)
    fit(model, optimizer)
    states = {
        "model": torch.load(save(model, tmp_path / "model.pth", strategy)),
        "optimizers": [copy.deepcopy(optimizer.state_dict())],
        "reporter": Reporter().state_dict(),
        "schedulers": [],
    }
    torch.save(states, tmp_path / "checkpoint.pth")
    expected = output(fit(model, optimizer))

    for _ in range(2):  # stop and resume two times
        resumed = build(adapter_type, base)
        optimizer = adam(resumed)
        Trainer.resume(
            tmp_path / "checkpoint.pth",
            resumed,
            Reporter(),
            [optimizer],
            [],
            None,
            strict=False,
        )
        assert_same_output(fit(resumed, optimizer), expected)


@all_types
@all_strategies
def test_train_again_three_times(base, tmp_path, adapter_type, strategy):
    """Each training starts from the model of the last one with init_param."""
    init_param = [base]
    pretrained = Model()
    pretrained.load_state_dict(torch.load(base))
    expected = output(pretrained)
    for stage in range(3):
        model = build(adapter_type, *init_param)
        assert_same_output(model, expected)
        before = output(model)
        expected = output(fit(model))
        assert not torch.allclose(before, expected, atol=1e-3)
        path = save(model, tmp_path / f"stage{stage}.pth", strategy)
        init_param = [path] if strategy == "all" else [base, path]

        # Inference loads init_param of this stage and then the checkpoint.
        assert_same_output(build(adapter_type, *init_param), expected)
    torch.testing.assert_close(
        model.train().tall.weight.data, torch.load(base)["tall.weight"]
    )


@pytest.mark.parametrize("old", [t for t in CONFS if t != "dora"])
@pytest.mark.parametrize("new", CONFS)
def test_new_adapter_on_a_trained_model(base, tmp_path, old, new):
    """The merged model becomes the pretrained model of a new adapter."""
    trained = fit(build(old, base))
    path = save(trained, tmp_path / "model.pth")
    conf = {"rank": 3} if new in ("lora", "dora", "pissa") else {}
    if new in ("svft", "ssvd") and old == new:
        conf = {"off_diag": 2} if new == "svft" else {"rotation_ratio": 1.0}
    model = build(new, path, ignore_init_mismatch=True, **conf)
    assert_same_output(model, output(trained))
    expected = output(fit(model))
    path = save(model, tmp_path / "new.pth")
    assert_same_output(build(new, path, **conf), expected)


@all_types
def test_same_rank_of_another_method(base, tmp_path, adapter_type):
    """lora_A and lora_B of LoRA are not taken for those of another method."""
    trained = fit(build("lora", base))
    path = save(trained, tmp_path / "model.pth")
    model = build(adapter_type, path, ignore_init_mismatch=True)
    assert_same_output(model, output(trained))


@all_types
def test_other_pretrained_weights_replace_a_trained_adapter(base, adapter_type):
    other = Model()
    model = fit(build(adapter_type, base))
    model.load_state_dict(other.state_dict(), strict=False)
    assert_same_output(model, output(other))


@all_types
def test_error_while_loading(base, adapter_type):
    model = fit(build(adapter_type, base))
    expected = output(model)
    with pytest.raises(RuntimeError, match="unknown"):
        model.load_state_dict({"unknown": torch.zeros(1)})
    assert_same_output(model, expected)


@all_types
@pytest.mark.parametrize("strategy", ["all", "adapter_only"])
def test_average_of_equal_models(base, tmp_path, adapter_type, strategy):
    trained = fit(build(adapter_type, base))
    reporter = Reporter()
    for epoch in (1, 2):
        reporter.set_epoch(epoch)
        with reporter.observe("valid") as sub:
            sub.register({"acc": 0.5})
            sub.next()
        save(trained, tmp_path / f"{epoch}epoch.pth", strategy)
    average_nbest_models(tmp_path, reporter, [("valid", "acc", "max")], nbest=2)
    model = build(adapter_type, base, tmp_path / "valid.acc.ave_2best.pth")
    assert_same_output(model, output(trained))


@all_types
def test_average_keeps_its_output_in_train_mode(base, tmp_path, adapter_type):
    """Training that starts from an average has the output of the average."""
    states = []
    for _ in range(2):
        model = fit(build(adapter_type, base))
        states.append({k: v.clone() for k, v in model.state_dict().items()})
    average = {
        k: v if v.dtype == torch.bool else (v + states[1][k]) / 2
        for k, v in states[0].items()
    }
    model = build(adapter_type, base)
    model.load_state_dict(average)
    assert_same_output(model, output(model))


@all_types
def test_half_precision(base, adapter_type):
    trained = fit(build(adapter_type, base))
    half = copy.deepcopy(trained).to(torch.bfloat16)
    y = half(X.to(torch.bfloat16)).float()
    torch.testing.assert_close(y, output(trained), atol=0.1, rtol=0)
    # a model that is created in half precision
    build(adapter_type).to(torch.bfloat16).train()(X.to(torch.bfloat16))


@all_types
def test_autocast(base, adapter_type):
    model = build(adapter_type, base)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model.train()
        model(X).sum().backward()
    fit(model).train()
    assert all(p.dtype == torch.float32 for p in model.parameters())
    torch.testing.assert_close(model.tall.weight.data, torch.load(base)["tall.weight"])


def test_tied_weight_is_not_changed():
    """Merging does not change a layer that shared the weight of the embedding."""
    model = torch.nn.ModuleDict(
        {"embed": torch.nn.Embedding(7, 4), "out": torch.nn.Linear(4, 7)}
    )
    model["out"].weight = model["embed"].weight
    weight = model["out"].weight.detach().clone()
    create_adapter(model, "lora", {"rank": 2, "alpha": 2, "target_modules": ["embed"]})
    model.train()
    torch.nn.init.normal_(model["embed"].lora_A)
    model.eval()
    assert not torch.allclose(model["embed"].weight, weight)
    assert torch.equal(model["out"].weight, weight)


@all_types
def test_create_adapter_again_keeps_the_adapter(base, adapter_type):
    model = fit(build(adapter_type, base))
    expected = output(model)
    conf = {**CONFS[adapter_type], "target_modules": ["tall", "wide"]}
    create_adapter(model, "lora", {"adapter_type": adapter_type, **conf})
    assert sum(isinstance(m, LoRALayer) for m in model.modules()) == 2
    assert_same_output(model, expected)


def test_create_adapter_errors():
    with pytest.raises(ValueError, match="Unsupported adapter_type"):
        create_adapter(
            Model(), "lora", {"target_modules": ["tall"], "adapter_type": "unknown"}
        )
    with pytest.raises(ValueError, match="does not support torch.nn.Embedding"):
        create_adapter(
            torch.nn.ModuleDict({"embed": torch.nn.Embedding(3, 2)}),
            "lora",
            {"target_modules": ["embed"], "adapter_type": "dora"},
        )
