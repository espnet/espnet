import copy

import pytest
import torch

from espnet2.iterators.abs_iter_factory import AbsIterFactory
from espnet2.train.abs_espnet_model import AbsESPnetModel
from espnet2.train.distributed_utils import DistributedOption
from espnet2.train.reporter import Reporter
from espnet2.train.trainer import Trainer, TrainerOptions


class ToyModel(AbsESPnetModel):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 1)

    def forward(self, x, **kwargs):
        loss = self.linear(x).pow(2).mean()
        # loss.detach() shares the storage of loss, as in the ESPnet models
        return dict(loss=loss, stats=dict(loss=loss.detach()), weight=x.new_ones(1))

    def collect_feats(self, **kwargs):
        return {}


class ToyIterFactory(AbsIterFactory):
    def build_iter(self, epoch, shuffle=None):
        return [(["utt"], dict(x=torch.ones(1, 2)))]


def _options(output_dir, max_epoch, resume, patience, accum_grad=1):
    return TrainerOptions(
        ngpu=0,
        resume=resume,
        use_amp=False,
        train_dtype="float32",
        grad_noise=False,
        accum_grad=accum_grad,
        grad_clip=5.0,
        grad_clip_type=2.0,
        log_interval=None,
        no_forward_run=False,
        use_matplotlib=False,
        use_tensorboard=False,
        use_wandb=False,
        adapter="lora",
        use_adapter=False,
        save_strategy="all",
        output_dir=output_dir,
        max_epoch=max_epoch,
        seed=0,
        sharded_ddp=False,
        patience=patience,
        keep_nbest_models=1,
        nbest_averaging_interval=0,
        early_stopping_criterion=("valid", "loss", "min"),
        best_model_criterion=[("valid", "loss", "min")],
        val_scheduler_criterion=("valid", "loss"),
        unused_parameters=False,
        wandb_model_log_interval=-1,
        create_graph_in_tensorboard=False,
        gradient_as_bucket_view=True,
        ddp_comm_hook=None,
    )


def _run(output_dir, max_epoch, resume, patience):
    model = ToyModel()
    # With a zero learning rate the loss never improves, so the training is
    # stopped early once the patience is exceeded.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    options = _options(output_dir, max_epoch, resume, patience)
    Trainer.run(
        model=model,
        optimizers=[optimizer],
        schedulers=[None],
        train_iter_factory=ToyIterFactory(),
        valid_iter_factory=ToyIterFactory(),
        plot_attention_iter_factory=None,
        trainer_options=options,
        distributed_option=DistributedOption(),
    )
    reporter = Reporter()
    reporter.load_state_dict(torch.load(output_dir / "checkpoint.pth")["reporter"])
    return reporter.get_epoch()


def test_resume_after_early_stopping_does_not_train_more(tmp_path):
    # The loss of epoch 1 is the best, so the training stops after epoch 3.
    assert _run(tmp_path, max_epoch=10, resume=False, patience=1) == 3
    assert _run(tmp_path, max_epoch=10, resume=True, patience=1) == 3


def test_resume_after_early_stopping_with_larger_patience_continues(tmp_path):
    assert _run(tmp_path, max_epoch=10, resume=False, patience=1) == 3
    assert _run(tmp_path, max_epoch=10, resume=True, patience=3) == 5


def test_train_one_epoch_with_grad_accumulation(tmp_path):
    """accum_grad=2: the same updates as a hand-written loop, every step reported.

    The statistics are registered after backward(), and the reported train loss
    is the mean of the losses: the trainer does not divide the loss in place by
    accum_grad, which would divide loss.detach() in the statistics too.
    """
    torch.manual_seed(0)
    model = ToyModel()
    reference = copy.deepcopy(model)
    batches = [(["utt"], dict(x=torch.full((1, 2), float(i)))) for i in range(1, 5)]

    reporter = Reporter()
    with reporter.observe("train", 1) as sub_reporter:
        Trainer.train_one_epoch(
            model=model,
            iterator=batches,
            optimizers=[torch.optim.SGD(model.parameters(), lr=0.1)],
            schedulers=[None],
            scaler=None,
            reporter=sub_reporter,
            summary_writer=None,
            options=_options(tmp_path, 1, False, 1, accum_grad=2),
            distributed_option=DistributedOption(),
        )

    optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    losses = []
    for i, (_, batch) in enumerate(batches, 1):
        loss = reference(**batch)["loss"]
        losses.append(loss.item())
        (loss / 2).backward()
        if i % 2 == 0:
            torch.nn.utils.clip_grad_norm_(reference.parameters(), 5.0)
            optimizer.step()
            optimizer.zero_grad()

    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p, q)
    assert reporter.get_value("train", "loss", 1) == pytest.approx(
        sum(losses) / len(losses)
    )


@pytest.mark.parametrize("first_batches,expected_steps", [(3, 3), (1, 2), (4, 3)])
def test_accumulation_tail_resume(tmp_path, first_batches, expected_steps):
    from espnet2.schedulers.abs_scheduler import AbsBatchStepScheduler

    class BatchScheduler(AbsBatchStepScheduler):
        def __init__(self):
            self.steps = 0

        def step(self, epoch=None):
            self.steps += 1

        def state_dict(self):
            return {"steps": self.steps}

        def load_state_dict(self, state):
            self.steps = state["steps"]

    class Factory(AbsIterFactory):
        def build_iter(self, epoch, shuffle=None):
            n = first_batches if epoch == 1 else 2
            return [
                ([str(i)], {"x": torch.full((1, 2), float(i + 1))}) for i in range(n)
            ]

    class CaptureTrainer(Trainer):
        gradients = []

        @classmethod
        def train_one_epoch(cls, **kwargs):
            result = super().train_one_epoch(**kwargs)
            cls.gradients.append([p.grad for p in kwargs["model"].parameters()])
            return result

    def run(directory, epochs, resume):
        torch.manual_seed(123)
        model = ToyModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = BatchScheduler()
        opts = _options(directory, epochs, resume, None, accum_grad=2)
        opts.grad_clip = 1000.0
        CaptureTrainer.gradients = []
        CaptureTrainer.run(
            model,
            [optimizer],
            [scheduler],
            Factory(),
            Factory(),
            None,
            opts,
            DistributedOption(),
        )
        checkpoint = torch.load(directory / "checkpoint.pth", weights_only=False)
        return model, scheduler, checkpoint, CaptureTrainer.gradients

    continuous, resumed = tmp_path / "continuous", tmp_path / "resumed"
    continuous.mkdir()
    resumed.mkdir()
    full_model, full_sched, full_state, grads = run(continuous, 2, False)
    assert all(g is None for epoch in grads for g in epoch)
    _, first_sched, first_state, grads = run(resumed, 1, False)
    assert all(g is None for epoch in grads for g in epoch)
    assert first_sched.steps == (first_batches + 1) // 2
    model, sched, state, grads = run(resumed, 2, True)
    assert all(g is None for epoch in grads for g in epoch)
    for a, b in zip(full_model.parameters(), model.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert sched.steps == full_sched.steps == expected_steps
    assert all(
        v["step"] == expected_steps for v in state["optimizers"][0]["state"].values()
    )
    assert first_state["schedulers"][0]["steps"] == (first_batches + 1) // 2
    assert state["schedulers"] == full_state["schedulers"]
    reporter = Reporter()
    reporter.load_state_dict(state["reporter"])
    assert reporter.stats[1]["train"]["total_count"] == first_batches
    assert reporter.stats[2]["train"]["total_count"] == first_batches + 2
    assert reporter.has("train", "grad_norm", 1)
    assert reporter.has("train", "optim0_lr0", 1)


def test_tail_step_reported_on_last_batch(tmp_path):
    torch.manual_seed(123)
    model = ToyModel()
    reporter = Reporter()
    batches = [([str(i)], {"x": torch.ones(1, 2) * (i + 1)}) for i in range(3)]
    with reporter.observe("train", 1) as sub:
        Trainer.train_one_epoch(
            model,
            batches,
            [torch.optim.SGD(model.parameters(), lr=0.01)],
            [None],
            None,
            sub,
            None,
            _options(tmp_path, 1, False, None, 2),
            DistributedOption(),
        )
        assert sub.count == 3
        assert len(sub.stats["grad_norm"]) == 3
        assert torch.isfinite(torch.tensor(sub.stats["grad_norm"][-1].value))
        assert sub.stats["optim0_lr0"][-1].value == pytest.approx(0.01)


def test_invalid_tail_skips_update(tmp_path, caplog):
    model = ToyModel()
    before = copy.deepcopy(model.state_dict())

    # Corrupt the accumulated gradient after backward computes finite values,
    # so anomaly detection does not intercept the trainer's nonfinite check.
    def inject_nonfinite(parameter):
        parameter.grad.fill_(float("inf"))

    model.linear.weight.register_post_accumulate_grad_hook(inject_nonfinite)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    reporter = Reporter()
    with torch.autograd.set_detect_anomaly(True), reporter.observe("train", 1) as sub:
        invalid = Trainer.train_one_epoch(
            model,
            [(["x"], {"x": torch.ones(1, 2)})],
            [optimizer],
            [None],
            None,
            sub,
            None,
            _options(tmp_path, 1, False, None, 2),
            DistributedOption(),
        )
    assert invalid
    assert "Skipping updating the model" in caplog.text
    assert not optimizer.state
    assert all(p.grad is None for p in model.parameters())
    for k, value in model.state_dict().items():
        torch.testing.assert_close(value, before[k])


def test_short_tail_uses_accumulation_scaling(tmp_path):
    torch.manual_seed(42)
    model = ToyModel()
    reference = copy.deepcopy(model)
    batch = {"x": torch.ones(1, 2)}
    reporter = Reporter()
    with reporter.observe("train", 1) as sub:
        Trainer.train_one_epoch(
            model,
            [(["x"], dict(batch))],
            [torch.optim.SGD(model.parameters(), lr=0.01)],
            [None],
            None,
            sub,
            None,
            _options(tmp_path, 1, False, None, 2),
            DistributedOption(),
        )
    optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    (reference(**batch)["loss"] / 2).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 5.0)
    optimizer.step()
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p, q)


def test_no_forward_does_not_step_tail(tmp_path):
    model = ToyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    opts = _options(tmp_path, 1, False, None, 2)
    opts.no_forward_run = True
    reporter = Reporter()
    with reporter.observe("train", 1) as sub:
        invalid = Trainer.train_one_epoch(
            model,
            [(["x"], {"x": torch.ones(1, 2)})],
            [optimizer],
            [None],
            None,
            sub,
            None,
            opts,
            DistributedOption(),
        )
        assert sub.count == 1
    assert not invalid
    assert not optimizer.state
    assert all(p.grad is None for p in model.parameters())
