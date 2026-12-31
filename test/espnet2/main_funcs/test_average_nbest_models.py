import pytest
import torch

from espnet2.asr.decoder.s4_decoder import S4Decoder
from espnet2.main_funcs.average_nbest_models import (
    accumulate_state_dict,
    average_nbest_models,
    divide_state_dict,
)
from espnet2.train.reporter import Reporter


@pytest.fixture
def reporter():
    _reporter = Reporter()
    _reporter.set_epoch(1)
    with _reporter.observe("valid") as sub:
        sub.register({"acc": 0.4})
        sub.next()

    _reporter.set_epoch(2)
    with _reporter.observe("valid") as sub:
        sub.register({"acc": 0.5})
        sub.next()

    _reporter.set_epoch(3)
    with _reporter.observe("valid") as sub:
        sub.register({"acc": 0.6})
        sub.next()

    return _reporter


@pytest.fixture
def output_dir(tmp_path):
    _output_dir = tmp_path / "out"
    _output_dir.mkdir()
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 1, 3),
        torch.nn.BatchNorm2d(1),
        torch.nn.Linear(1, 1),
        torch.nn.LSTM(1, 1),
        torch.nn.LayerNorm(1),
    )
    torch.save(model.state_dict(), _output_dir / "1epoch.pth")
    torch.save(model.state_dict(), _output_dir / "2epoch.pth")
    torch.save(model.state_dict(), _output_dir / "3epoch.pth")
    return _output_dir


@pytest.mark.parametrize("nbest", [0, 1, 2, 3, 4, [1, 2, 3, 5], []])
def test_average_nbest_models(reporter, output_dir, nbest):
    # Repeat twice to check the case of existing files.
    for _ in range(2):
        average_nbest_models(
            reporter=reporter,
            output_dir=output_dir,
            best_model_criterion=[("valid", "acc", "max")],
            nbest=nbest,
        )


@pytest.mark.parametrize("nbest", [0, 1, 2, 3, 4, [1, 2, 3, 5], []])
def test_average_nbest_models_0epoch_reporter(output_dir, nbest):
    # Repeat twice to check the case of existing files.
    for _ in range(2):
        average_nbest_models(
            reporter=Reporter(),
            output_dir=output_dir,
            best_model_criterion=[("valid", "acc", "max")],
            nbest=nbest,
        )


def test_average_nbest_models_reads_each_checkpoint_as_it_was_saved(tmp_path):
    # A checkpoint is loaded once and kept for the other criteria and nbest
    # values, so an average must not be written into it.
    reporter = Reporter()
    for e in (1, 2, 3):
        reporter.set_epoch(e)
        with reporter.observe("valid") as sub:
            # epoch 1 is the best by both criteria, epoch 3 the worst
            sub.register({"loss": float(e), "acc": 1.0 - 0.1 * e})
            sub.next()
        torch.save({"w": torch.tensor([float(e)])}, tmp_path / f"{e}epoch.pth")

    average_nbest_models(
        reporter=reporter,
        output_dir=tmp_path,
        best_model_criterion=[("valid", "loss", "min"), ("valid", "acc", "max")],
        nbest=[2, 3],
    )

    expected = {
        "valid.loss.ave_2best.pth": 1.5,
        "valid.loss.ave_3best.pth": 2.0,
        "valid.acc.ave_2best.pth": 1.5,
        "valid.acc.ave_3best.pth": 2.0,
    }
    for name, value in expected.items():
        assert torch.load(tmp_path / name)["w"].item() == pytest.approx(value), name


def test_accumulate_state_dict_averages_floats_only():
    """Floats are averaged, counters summed, other ints and bools kept."""
    states = [
        {
            "w": torch.tensor([1.0, 2.0]),
            "c": torch.tensor([1.0 + 1.0j]),
            "bn.num_batches_tracked": torch.tensor(10),
            "kernel.L": torch.tensor(228),
            "mask": torch.tensor([True, False]),
        },
        {
            "w": torch.tensor([3.0, 6.0]),
            "c": torch.tensor([3.0 + 5.0j]),
            "bn.num_batches_tracked": torch.tensor(30),
            "kernel.L": torch.tensor(228),
            "mask": torch.tensor([True, False]),
        },
    ]
    total = states[0].copy()
    accumulate_state_dict(total, states[1])
    divide_state_dict(total, 2)

    torch.testing.assert_close(total["w"], torch.tensor([2.0, 4.0]))
    torch.testing.assert_close(total["c"], torch.tensor([2.0 + 3.0j]))
    assert total["bn.num_batches_tracked"].item() == 40
    assert total["kernel.L"].item() == 228
    assert total["kernel.L"].dtype == torch.int64
    assert total["mask"].tolist() == [True, False]


def _s4_decoder():
    return S4Decoder(
        vocab_size=6,
        encoder_output_size=4,
        n_layers=1,
        layer=[{"_name_": "s4", "keops": True}, {"_name_": "ff"}],
        norm="layer",
        residual="residual",
    ).to(dtype=torch.float64)


@pytest.mark.execution_timeout(20)
def test_average_nbest_models_of_identical_s4_models_is_the_same_model(tmp_path):
    """Averaging copies of one S4 decoder gives that decoder back.

    The S4 kernel length L is an integer buffer. Summing it instead of keeping
    it changes the kernel and thus the output.
    """
    torch.manual_seed(0)
    enc = torch.randn(1, 10, 4, dtype=torch.float64)
    ys = torch.randint(0, 6, (1, 7))
    decoder = _s4_decoder().eval()
    with torch.no_grad():
        # The first forward sets the kernel length L of each S4 layer
        expected, _ = decoder(enc, torch.tensor([10]), ys, torch.tensor([7]))
    lengths = {
        k: v.item() for k, v in decoder.state_dict().items() if k.endswith("kernel.L")
    }
    assert lengths and all(v > 0 for v in lengths.values())

    reporter = Reporter()
    for e in (1, 2, 3):
        torch.save(decoder.state_dict(), tmp_path / f"{e}epoch.pth")
        reporter.set_epoch(e)
        with reporter.observe("valid") as sub:
            sub.register({"acc": 0.1 * e})
            sub.next()
    average_nbest_models(
        reporter=reporter,
        output_dir=tmp_path,
        best_model_criterion=[("valid", "acc", "max")],
        nbest=3,
    )
    averaged = torch.load(tmp_path / "valid.acc.ave_3best.pth")
    assert {k: averaged[k].item() for k in lengths} == lengths

    decoder = _s4_decoder().eval()
    decoder.load_state_dict(averaged)
    with torch.no_grad():
        logits, _ = decoder(enc, torch.tensor([10]), ys, torch.tensor([7]))
    torch.testing.assert_close(logits, expected, rtol=0, atol=1e-12)
