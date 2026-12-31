"""Tests for ``create_lora_adapter``'s ``adapter_type`` backend dispatch.

These tests live in a separate file from ``test_create_adapter_fn.py`` so
they do not get skipped when ``transformers`` / ``s3prl`` are unavailable
(those packages are needed by the Houlsby tests, not by LoRA backends).
"""

import pytest
import torch

from espnet2.asr.decoder.transformer_decoder import TransformerDecoder
from espnet2.layers.create_adapter_fn import create_lora_adapter
from espnet2.layers.lora import (
    DoraLinear,
    PiSSALinear,
    SSVDLinear,
    SVFTLinear,
    load_adapted_state_dict,
    lora_state_dict,
)
from espnet2.layers.lora import Linear as LoraLinear
from espnet2.main_funcs.average_nbest_models import average_nbest_models
from espnet2.train.reporter import Reporter


def init_decoder_model():
    return TransformerDecoder(
        vocab_size=10,
        encoder_output_size=40,
        attention_heads=4,
        linear_units=40,
        num_blocks=2,
        input_layer="embed",
    )


@pytest.mark.parametrize(
    "adapter_type, expected_cls, extra_kwargs",
    [
        ("lora", LoraLinear, {}),
        ("dora", DoraLinear, {}),
        ("pissa", PiSSALinear, {}),
        ("svft", SVFTLinear, {}),
        ("ssvd", SSVDLinear, {"rotation_ratio": 0.5}),
    ],
)
def test_create_lora_adapter_backend_dispatch(adapter_type, expected_cls, extra_kwargs):
    model = init_decoder_model()
    create_lora_adapter(
        model=model,
        rank=2,
        alpha=4,
        target_modules=["linear_q"],
        adapter_type=adapter_type,
        **extra_kwargs,
    )
    linear_q = model.decoders[0].self_attn.linear_q
    assert isinstance(
        linear_q, expected_cls
    ), f"adapter_type={adapter_type!r} did not produce {expected_cls.__name__}"
    # At least one adapter parameter must be trainable. (Freezing the
    # pretrained .weight is the caller's responsibility -- e.g. via the
    # YAML `freeze_param` field or `mark_only_lora_as_trainable`.)
    trainable = [n for n, p in linear_q.named_parameters() if p.requires_grad]
    assert any(
        n != "weight" and n != "bias" for n in trainable
    ), f"{adapter_type}: no adapter parameter is trainable: {trainable}"


def test_create_lora_adapter_unknown_backend_raises():
    model = init_decoder_model()
    with pytest.raises(ValueError, match="Unsupported adapter_type"):
        create_lora_adapter(
            model=model,
            rank=2,
            alpha=4,
            target_modules=["linear_q"],
            adapter_type="not_a_real_backend",
        )


def test_create_lora_adapter_ssvd_forwards_rotation_ratio():
    model = init_decoder_model()
    create_lora_adapter(
        model=model,
        rank=0,
        alpha=4,
        target_modules=["linear_q"],
        adapter_type="ssvd",
        rotation_ratio=0.25,
    )
    linear_q = model.decoders[0].self_attn.linear_q
    assert isinstance(linear_q, SSVDLinear)
    # rotation_ratio=0.25 of min(40, 40)=40 -> k_trainable=10
    assert linear_q.k_trainable == 10


BACKENDS = [
    ("lora", {}),
    ("dora", {}),
    ("pissa", {}),
    ("svft", {}),
    ("ssvd", {"rotation_ratio": 0.5}),
]


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_q = torch.nn.Linear(12, 12)

    def forward(self, x):
        return self.linear_q(x)


def _adapted(adapter_type, extra_kwargs):
    torch.manual_seed(999)  # random init, deliberately != the pretrained weights
    model = _Tiny()
    create_lora_adapter(
        model=model,
        rank=4,
        alpha=8,
        target_modules=["linear_q"],
        adapter_type=adapter_type,
        **extra_kwargs,
    )
    return model


@pytest.mark.parametrize("adapter_type,extra_kwargs", BACKENDS)
def test_backend_end_to_end_train_save_infer(adapter_type, extra_kwargs):
    """Walk the real ESPnet order: create_adapter -> init_param -> train -> infer.

    `AbsTask.build_model` calls `create_adapter` (which ends with
    `model.eval()`) *before* `init_param` is loaded, and `Trainer` saves the
    checkpoint while the model is still in eval mode. Every backend must come
    out of that sequence producing the same output it produced during training.
    """
    torch.manual_seed(0)
    pretrained = _Tiny().state_dict()
    x = torch.randn(3, 12)

    model = _adapted(adapter_type, extra_kwargs)
    dst = model.state_dict()
    dst.update(pretrained)  # what load_pretrained_model() does for init_param
    model.load_state_dict(dst)

    model.train()
    y_init = model(x)
    y_base = torch.nn.functional.linear(
        x, pretrained["linear_q.weight"], pretrained["linear_q.bias"]
    )
    assert torch.allclose(y_init, y_base, atol=1e-4), (
        f"{adapter_type}: the adapter must be an identity at init, i.e. it must "
        f"factorize the weight loaded by init_param, not the constructor's."
    )

    with torch.no_grad():  # stand in for a few optimizer steps
        for name, p in model.named_parameters():
            if not name.startswith("linear_q.weight") and not name.startswith(
                "linear_q.bias"
            ):
                p.add_(torch.randn_like(p) * 0.05)

    model.train()
    y_train = model(x).detach()
    model.eval()  # Trainer validates, then saves from eval mode
    y_eval = model(x).detach()
    assert torch.allclose(
        y_train, y_eval, atol=1e-4
    ), f"{adapter_type}: eval() changed the output"
    ckpt = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # A fresh inference process: build, adapt, load, eval.
    infer = _adapted(adapter_type, extra_kwargs)
    infer.load_state_dict(ckpt)
    infer.eval()
    assert torch.allclose(infer(x).detach(), y_eval, atol=1e-4), (
        f"{adapter_type}: inference output differs from training; the merge "
        f"bookkeeping did not survive the checkpoint round trip."
    )

    # Resuming training from the same checkpoint must also be consistent.
    resumed = _adapted(adapter_type, extra_kwargs)
    resumed.load_state_dict(ckpt)
    resumed.train()
    assert torch.allclose(
        resumed(x).detach(), y_train, atol=1e-4
    ), f"{adapter_type}: resumed training output differs"


@pytest.mark.parametrize("save_strategy", ["adapter_only", "required_grad_only"])
@pytest.mark.parametrize("adapter_type,extra_kwargs", BACKENDS)
def test_checkpoint_without_frozen_weights(adapter_type, extra_kwargs, save_strategy):
    """A checkpoint without the frozen weights restores the trained output."""
    torch.manual_seed(0)
    pretrained = _Tiny().state_dict()
    x = torch.randn(3, 12)

    def build():
        model = _adapted(adapter_type, extra_kwargs)
        model.load_state_dict({**model.state_dict(), **pretrained})
        model.linear_q.weight.requires_grad = False
        model.linear_q.bias.requires_grad = False
        return model

    model = build()
    model.train()
    y_base = model(x).detach()
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.3)
    y_train = model(x).detach()
    assert not torch.allclose(y_train, y_base, atol=1e-2)

    model.eval()
    if save_strategy == "adapter_only":
        ckpt = lora_state_dict(model)
    else:
        frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
        ckpt = {k: v for k, v in model.state_dict().items() if k not in frozen}
    ckpt = {k: v.detach().clone() for k, v in ckpt.items()}
    assert "linear_q.weight" not in ckpt

    # Inference: the model is in eval mode, as create_lora_adapter leaves it.
    infer = build()
    load_adapted_state_dict(infer, ckpt)
    assert not infer.training
    assert torch.allclose(infer(x), y_train, atol=1e-4)

    # Loading twice does not add the adapter twice.
    load_adapted_state_dict(infer, ckpt)
    assert torch.allclose(infer(x), y_train, atol=1e-4)

    # Resuming: training continues, then validates in eval mode.
    resumed = build()
    load_adapted_state_dict(resumed, ckpt)
    resumed.train()
    assert torch.allclose(resumed(x), y_train, atol=1e-4)
    resumed.eval()
    assert torch.allclose(resumed(x), y_train, atol=1e-4)


@pytest.mark.parametrize("adapter_type,extra_kwargs", BACKENDS)
def test_adapter_state_has_no_integer_buffer(adapter_type, extra_kwargs):
    """average_nbest_models() sums integer entries instead of averaging them."""
    model = _adapted(adapter_type, extra_kwargs)
    integers = [
        k
        for k, v in model.state_dict().items()
        if not v.is_floating_point() and v.dtype != torch.bool
    ]
    assert integers == []


def test_load_adapted_state_dict_restores_the_mode_after_an_error():
    model = _adapted("lora", {})
    with pytest.raises(RuntimeError):
        load_adapted_state_dict(model, {"unknown": torch.zeros(1)}, strict=True)
    assert not model.linear_q.training
    assert model.linear_q.merged


@pytest.mark.parametrize("adapter_type,extra_kwargs", BACKENDS)
def test_average_of_equal_adapter_checkpoints(tmp_path, adapter_type, extra_kwargs):
    """The average of two equal adapter checkpoints restores the trained output."""
    torch.manual_seed(0)
    pretrained = _Tiny().state_dict()
    x = torch.randn(3, 12)
    model = _adapted(adapter_type, extra_kwargs)
    model.load_state_dict({**model.state_dict(), **pretrained})
    model.train()
    model(x)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name not in pretrained:
                p.add_(torch.randn_like(p) * 0.3)
    y_train = model(x).detach()
    model.eval()

    reporter = Reporter()
    for epoch in (1, 2):
        reporter.set_epoch(epoch)
        with reporter.observe("valid") as sub:
            sub.register({"acc": 0.5})
            sub.next()
        torch.save(lora_state_dict(model), tmp_path / f"{epoch}epoch.pth")
    average_nbest_models(tmp_path, reporter, [("valid", "acc", "max")], nbest=2)

    infer = _adapted(adapter_type, extra_kwargs)
    infer.load_state_dict({**infer.state_dict(), **pretrained})
    load_adapted_state_dict(infer, torch.load(tmp_path / "valid.acc.ave_2best.pth"))
    assert torch.allclose(infer(x), y_train, atol=1e-4)


@pytest.mark.parametrize("rotation_map", ["linear", "cayley"])
@pytest.mark.parametrize("in_features,out_features", [(12, 20), (20, 12)])
def test_ssvd_weight_matches_the_full_product(rotation_map, in_features, out_features):
    """The rank-k change gives u diag(sigma) A v, with A the rotation."""
    torch.manual_seed(0)
    layer = SSVDLinear(
        in_features, out_features, rotation_ratio=0.5, rotation_map=rotation_map
    )
    x = torch.randn(3, in_features)
    layer(x)
    with torch.no_grad():
        for p in (layer.s, layer.gate, layer.K_vec):
            p.add_(torch.randn_like(p) * 0.1)

    k = layer.k_trainable
    step = torch.zeros(k, k)
    step[tuple(layer.K_triu_idx)] = -layer.K_vec.detach()
    step = step - step.T
    eye = torch.eye(k)
    rotation = torch.eye(layer.r_ssvd)
    if rotation_map == "cayley":
        rotation[:k, :k] = torch.linalg.solve(eye - step, eye + step)
    else:
        rotation[:k, :k] = eye + 2 * step
    weight = layer.u @ torch.diag(layer.get_sigma().detach()) @ rotation @ layer.v
    if out_features < in_features:
        weight = weight.T
    expected = torch.nn.functional.linear(x, weight, layer.bias)
    assert torch.allclose(layer(x), expected, atol=1e-5)
    layer.eval()
    assert torch.allclose(layer(x), expected, atol=1e-5)


def test_initialization_flag_is_read_again_after_loading():
    """A loaded state dict without the SVD makes the layer compute it again."""
    fresh = SSVDLinear(8, 8, rotation_ratio=0.5).state_dict()
    layer = SSVDLinear(8, 8, rotation_ratio=0.5)
    x = torch.randn(2, 8)
    layer(x)
    layer.load_state_dict(fresh)
    y = layer(x)
    assert bool(layer.svd_initialized)
    expected = torch.nn.functional.linear(x, fresh["weight"], fresh["bias"])
    assert torch.allclose(y, expected, atol=1e-5)
