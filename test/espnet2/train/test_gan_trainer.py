import pytest
import torch

from espnet2.train.distributed_utils import DistributedOption
from espnet2.train.gan_trainer import GANTrainer, GANTrainerOptions
from espnet2.train.reporter import Reporter


class ToyGANModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.generator = torch.nn.Linear(2, 1)
        self.discriminator = torch.nn.Linear(1, 1)
        self.forward_generator_calls = []
        self.clear_generator_cache_calls = 0

    def forward(self, x, forward_generator=True):
        self.forward_generator_calls.append(forward_generator)
        y = self.generator(x)
        if not forward_generator:
            y = self.discriminator(y.detach())
        loss = y.square().mean()
        name = "generator_loss" if forward_generator else "discriminator_loss"
        return {
            "loss": loss,
            "stats": {name: loss.detach()},
            "weight": x.new_ones(1),
            "optim_idx": 0 if forward_generator else 1,
        }

    def clear_generator_cache(self):
        self.clear_generator_cache_calls += 1


def _train_one_batch(model, output_dir, skip_discriminator_prob):
    options = GANTrainerOptions(
        ngpu=0,
        resume=False,
        use_amp=False,
        train_dtype="float32",
        grad_noise=False,
        accum_grad=1,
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
        max_epoch=1,
        seed=0,
        sharded_ddp=False,
        patience=None,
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
        generator_first=True,
        skip_discriminator_prob=skip_discriminator_prob,
    )
    optimizers = [
        torch.optim.SGD(model.generator.parameters(), lr=0.1),
        torch.optim.SGD(model.discriminator.parameters(), lr=0.1),
    ]
    reporter = Reporter()
    reporter.set_epoch(1)

    with reporter.observe("train") as sub_reporter:
        GANTrainer.train_one_epoch(
            model=model,
            iterator=[(["utt"], {"x": torch.ones(1, 2)})],
            optimizers=optimizers,
            schedulers=[None, None],
            scaler=None,
            reporter=sub_reporter,
            summary_writer=None,
            options=options,
            distributed_option=DistributedOption(),
        )


def test_skip_discriminator_clears_generator_cache(tmp_path):
    model = ToyGANModel()

    _train_one_batch(model, tmp_path, skip_discriminator_prob=1.0)

    # The generator runs, but the discriminator is skipped before model.forward().
    assert model.forward_generator_calls == [True]
    # Skipping the discriminator clears the generator output cached for that turn.
    assert model.clear_generator_cache_calls == 1


@pytest.mark.parametrize("rank0_draw, skipped", [(0.1, True), (0.9, False)])
def test_skip_discriminator_follows_rank0(tmp_path, monkeypatch, rank0_draw, skipped):
    # The draw of this rank leads to the opposite decision to that of rank 0.
    monkeypatch.setattr(torch, "rand", lambda *_: torch.tensor([1.0 - rank0_draw]))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "broadcast", lambda tensor, src: tensor.fill_(rank0_draw)
    )
    model = ToyGANModel()

    _train_one_batch(model, tmp_path, skip_discriminator_prob=0.5)

    assert model.forward_generator_calls == ([True] if skipped else [True, False])
    assert model.clear_generator_cache_calls == int(skipped)
