from types import SimpleNamespace

import pytest

from espnet3.systems.snoar.src.callbacks import TeacherEMACallback


class _Model:
    def __init__(self):
        self.updates = 0

    def update_teacher(self):
        self.updates += 1


def _run(callback, trainer, module, steps):
    """Feed ``on_train_batch_end`` the global step after each batch."""
    for step in steps:
        trainer.global_step = step
        callback.on_train_batch_end(trainer, module, None, None, 0)


def test_teacher_moves_once_per_optimizer_step():
    model = _Model()
    module = SimpleNamespace(model=model)
    trainer = SimpleNamespace(global_step=0)
    cb = TeacherEMACallback()
    cb.on_train_start(trainer, module)
    # gradient accumulation over 2 batches: the step changes every other batch
    _run(cb, trainer, module, [0, 1, 1, 2, 2])
    assert model.updates == 2
    _run(cb, trainer, module, [5])  # several optimizer steps between two batches
    assert model.updates == 5


def test_resume_starts_from_the_restored_step():
    model = _Model()
    trainer = SimpleNamespace(global_step=1000)
    cb = TeacherEMACallback()
    cb.on_train_start(trainer, model)  # a module without `.model` is the model
    _run(cb, trainer, model, [1000, 1001])
    assert model.updates == 1


def test_first_batch_without_train_start_sets_the_reference():
    model = _Model()
    trainer = SimpleNamespace(global_step=7)
    cb = TeacherEMACallback()
    _run(cb, trainer, SimpleNamespace(model=model), [7, 7, 8])
    assert model.updates == 1


def test_model_without_update_teacher_raises():
    trainer = SimpleNamespace(global_step=0)
    module = SimpleNamespace(model=object())
    cb = TeacherEMACallback()
    cb.on_train_start(trainer, module)
    _run(cb, trainer, module, [0])  # no step taken yet: nothing is checked
    with pytest.raises(TypeError, match="needs a model with update_teacher"):
        _run(cb, trainer, module, [1])
