"""Tests for `espnet3.bin.speechlm.inference`."""

from espnet3.bin.speechlm.inference import get_parser, setup_worker_logger


def test_inference_parser_and_worker_logger(tmp_path):
    args = get_parser().parse_args(
        [
            "--train-config",
            str(tmp_path / "train.yaml"),
            "--inference-config",
            str(tmp_path / "infer.yaml"),
            "--model-checkpoint",
            str(tmp_path / "model.pt"),
            "--output-dir",
            str(tmp_path / "out"),
            "--test-unregistered-specifier",
            "dialogue:valid:valid.json",
            "--num-workers",
            "2",
            "--seed",
            "7",
        ]
    )
    assert args.num_workers == 2
    assert args.seed == 7
    assert args.test_unregistered_specifier == "dialogue:valid:valid.json"

    worker_logger = setup_worker_logger(rank=1)
    assert worker_logger.name == "inference_worker_1"
    assert len(worker_logger.handlers) == 1
