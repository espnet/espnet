"""Tests for `espnet3.bin.speechlm.inference`."""

from unittest.mock import patch

import pytest

from espnet3.bin.speechlm.inference import (
    get_parser,
    inference_worker,
    run,
    setup_worker_logger,
)


def _base_args(tmp_path, *extra):
    return get_parser().parse_args(
        [
            "--train-config",
            str(tmp_path / "train.yaml"),
            "--inference-config",
            str(tmp_path / "infer.yaml"),
            "--model-checkpoint",
            str(tmp_path / "model.pt"),
            "--output-dir",
            str(tmp_path / "out"),
            *extra,
        ]
    )


def test_inference_parser_and_worker_logger(tmp_path):
    args = _base_args(
        tmp_path,
        "--test-unregistered-specifier",
        "dialogue:valid:valid.json",
        "--num-workers",
        "2",
        "--seed",
        "7",
    )
    assert args.num_workers == 2
    assert args.seed == 7
    assert args.test_unregistered_specifier == "dialogue:valid:valid.json"

    worker_logger = setup_worker_logger(rank=1)
    assert worker_logger.name == "inference_worker_1"
    assert len(worker_logger.handlers) == 1


def test_inference_run_validation_and_cuda_guard(tmp_path):
    with pytest.raises(ValueError, match="must be positive"):
        run(_base_args(tmp_path, "--num-workers", "0"))
    with pytest.raises(ValueError, match="must be positive"):
        run(_base_args(tmp_path, "--world-size", "0"))
    with pytest.raises(ValueError, match="between 1 and --world-size"):
        run(_base_args(tmp_path, "--rank", "2", "--world-size", "1"))

    with patch(
        "espnet3.bin.speechlm.inference.torch.cuda.is_available", return_value=False
    ):
        assert run(_base_args(tmp_path)) == 1

    with patch(
        "espnet3.bin.speechlm.inference.torch.cuda.is_available", return_value=True
    ):
        with pytest.raises(ValueError, match="Provide either"):
            run(_base_args(tmp_path))
        with pytest.raises(ValueError, match="Provide only one"):
            run(
                _base_args(
                    tmp_path,
                    "--test-registered-specifier",
                    "dialogue:valid",
                    "--test-unregistered-specifier",
                    "dialogue:valid:valid.json",
                )
            )


def test_inference_run_launches_workers_and_reports_failures(tmp_path):
    launched = []

    def _make_process_cls(exitcodes):
        class _FakeProcess:
            def __init__(self, target, args):
                self.target = target
                self.args = args
                self.started = False
                self.joined = False
                self.exitcode = exitcodes[len(launched)]
                launched.append(self)

            def start(self):
                self.started = True

            def join(self):
                self.joined = True

        return _FakeProcess

    args = _base_args(
        tmp_path,
        "--test-unregistered-specifier",
        "dialogue:valid:valid.json",
        "--world-size",
        "2",
        "--rank",
        "2",
        "--num-workers",
        "2",
        "--seed",
        "13",
    )
    with (
        patch(
            "espnet3.bin.speechlm.inference.torch.cuda.is_available", return_value=True
        ),
        patch("espnet3.bin.speechlm.inference.mp.set_start_method") as set_method,
        patch("espnet3.bin.speechlm.inference.mp.Process", _make_process_cls([0, 0])),
    ):
        assert run(args) == 0

    set_method.assert_called_once_with("spawn", force=True)
    assert len(launched) == 2
    assert all(p.started and p.joined for p in launched)
    assert all(p.target is inference_worker for p in launched)
    assert [p.args[0] for p in launched] == [2, 3]
    assert [p.args[1] for p in launched] == [4, 4]
    assert launched[0].args[7] == tmp_path / "out" / "dialogue_valid"
    assert (tmp_path / "out" / "dialogue_valid").is_dir()

    launched.clear()
    with (
        patch(
            "espnet3.bin.speechlm.inference.torch.cuda.is_available", return_value=True
        ),
        patch("espnet3.bin.speechlm.inference.mp.set_start_method"),
        patch("espnet3.bin.speechlm.inference.mp.Process", _make_process_cls([0, 2])),
    ):
        with pytest.raises(RuntimeError, match="exit codes: \\[2\\]"):
            run(args)
