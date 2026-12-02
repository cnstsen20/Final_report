"""Tests for singular value decomposition functions."""

import numpy as np
import pytest
from numpy.typing import NDArray

from ai_final_report.svd import (
    calculate_explained_variance,
    calculate_reconstruction_error,
    compute_svd,
    reconstruct_image,
)


@pytest.fixture
def sample_matrix() -> NDArray[np.float64]:
    """Provide a simple matrix with known singular values."""
    return np.array(
        [
            [4.0, 0.0],
            [0.0, 3.0],
        ]
    )


def test_compute_svd(
    sample_matrix: NDArray[np.float64],
) -> None:
    """Check whether the singular values are correct."""
    _, s, _ = compute_svd(sample_matrix)

    np.testing.assert_allclose(s, [4.0, 3.0])


def test_full_reconstruction(
    sample_matrix: NDArray[np.float64],
) -> None:
    """Check reconstruction using all components."""
    U, s, Vt = compute_svd(sample_matrix)

    reconstructed = reconstruct_image(U, s, Vt, 2)

    np.testing.assert_allclose(reconstructed, sample_matrix, atol=1e-12)


def test_rank_one_reconstruction(
    sample_matrix: NDArray[np.float64],
) -> None:
    """Check reconstruction using only one component."""
    U, s, Vt = compute_svd(sample_matrix)

    reconstructed = reconstruct_image(U, s, Vt, 1)

    expected = np.array(
        [
            [4.0, 0.0],
            [0.0, 0.0],
        ]
    )

    np.testing.assert_allclose(reconstructed, expected)


def test_explained_variance() -> None:
    """Check the contribution ratios."""
    s = np.array([4.0, 3.0])

    ratios = calculate_explained_variance(s)

    np.testing.assert_allclose(ratios, [0.64, 0.36])

    assert np.sum(ratios) == pytest.approx(1.0)


def test_reconstruction_error(
    sample_matrix: NDArray[np.float64],
) -> None:
    """Check the relative reconstruction error."""
    U, s, Vt = compute_svd(sample_matrix)

    reconstructed = reconstruct_image(U, s, Vt, 1)

    error = calculate_reconstruction_error(sample_matrix, reconstructed)

    assert error == pytest.approx(0.6)


def test_error_decreases(
    sample_matrix: NDArray[np.float64],
) -> None:
    """Check whether adding components reduces the error."""
    U, s, Vt = compute_svd(sample_matrix)

    error_k1 = calculate_reconstruction_error(
        sample_matrix,
        reconstruct_image(U, s, Vt, 1),
    )

    error_k2 = calculate_reconstruction_error(
        sample_matrix,
        reconstruct_image(U, s, Vt, 2),
    )

    assert error_k2 < error_k1


def test_error_contribution_relationship(
    sample_matrix: NDArray[np.float64],
) -> None:
    """Check the relationship between error and contribution."""
    U, s, Vt = compute_svd(sample_matrix)

    ratios = calculate_explained_variance(s)

    reconstructed = reconstruct_image(U, s, Vt, 1)

    error = calculate_reconstruction_error(sample_matrix, reconstructed)

    expected_error = np.sqrt(1 - ratios[0])

    assert error == pytest.approx(expected_error)


@pytest.mark.parametrize("k", [0, -1, 3])
def test_invalid_k(
    sample_matrix: NDArray[np.float64],
    k: int,
) -> None:
    """Check whether invalid component counts raise an error."""
    U, s, Vt = compute_svd(sample_matrix)

    with pytest.raises(ValueError):
        reconstruct_image(U, s, Vt, k)


def test_zero_singular_values() -> None:
    """Check the handling of zero singular values."""
    with pytest.raises(ValueError):
        calculate_explained_variance(np.zeros(2))


def test_zero_original_matrix() -> None:
    """Check the handling of a zero original matrix."""
    original = np.zeros((2, 2))

    with pytest.raises(ValueError):
        calculate_reconstruction_error(original, original)
