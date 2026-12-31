import subprocess
import sys

import numpy as np
import pytest

from espnet2.fileio.npy_scp import NpyScpWriter


@pytest.mark.parametrize(
    "mix_type, generated, reference, scores",
    [
        ("sequence", [1, 2, 3, 4], "1 2 9 4", ("1.0000", "0.5000", "0.7500")),
        ("frame", [1, 3, 2, 4], "1 9 2 4", ("1.0000", "0.5000", "0.7500")),
        # The generated layers are one frame shorter than the reference layers
        ("sequence", [1, 2, 4, 5], "1 2 3 4 5 6", ("1.0000", "1.0000", "1.0000")),
        ("frame", [1, 4, 2, 5], "1 4 2 5 3 6", ("1.0000", "1.0000", "1.0000")),
        # The generated layers are one frame longer than the reference layers
        ("sequence", [1, 2, 9, 3, 4, 9], "1 2 3 4", ("0.6667", "0.6667", "0.6667")),
        ("frame", [1, 3, 2, 4, 9, 9], "1 3 2 4", ("0.6667", "0.6667", "0.6667")),
    ],
)
def test_multi_layer_accuracy(tmp_path, mix_type, generated, reference, scores):
    scp = tmp_path / "tokens.scp"
    with NpyScpWriter(tmp_path, scp) as writer:
        writer["utt"] = np.array(generated)
    ground_truth = tmp_path / "tokens.txt"
    ground_truth.write_text(f"utt {reference}\n")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "egs2.TEMPLATE.asr1.pyscripts.utils.evaluate_token_accuracy",
            scp,
            ground_truth,
            "q0 q1",
            "--outdir",
            tmp_path,
            "--discrete_token_layers",
            "2",
            "--mix_type",
            mix_type,
        ],
        check=True,
    )

    for name, score in zip(("q0", "q1", "multi"), scores):
        assert (tmp_path / name / "utt2accuracy").read_text() == f"utt {score}\n"
