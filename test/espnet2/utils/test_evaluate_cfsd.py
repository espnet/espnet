import numpy as np
import pytest

from egs2.TEMPLATE.asr1.pyscripts.utils.evaluate_cfsd import calculate_frechet_distance


def test_frechet_distance_of_the_same_distribution():
    x = np.random.RandomState(0).randn(100, 4)
    mu, sigma = x.mean(axis=0), np.cov(x, rowvar=False)
    assert calculate_frechet_distance(mu, sigma, mu, sigma) == pytest.approx(
        0, abs=1e-6
    )


def test_frechet_distance_of_diagonal_gaussians():
    # sum((mu1 - mu2) ** 2) + sum((std1 - std2) ** 2) = 5 + 8
    distance = calculate_frechet_distance(
        np.array([0.0, 0.0]),
        np.diag([1.0, 4.0]),
        np.array([1.0, 2.0]),
        np.diag([9.0, 16.0]),
    )
    assert distance == pytest.approx(13)
