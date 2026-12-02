
"""Singular value decomposition and reconstruction functions."""

import numpy as np


def compute_svd(matrix):
    """Compute the reduced singular value decomposition."""
    return np.linalg.svd(matrix, full_matrices=False)


def reconstruct_image(U, s, Vt, k):
    """Reconstruct an image using the first k components."""
    if not 1 <= k <= len(s):
        raise ValueError("k must be between 1 and the number of singular values.")

    return (U[:, :k] * s[:k]) @ Vt[:k, :]


def calculate_explained_variance(s):
    """Calculate the contribution ratio of each singular component."""
    squared_s = s**2
    total = np.sum(squared_s)

    if total == 0:
        raise ValueError("The total squared singular value must be positive.")

    return squared_s / total


def calculate_reconstruction_error(original, reconstructed):
    """Calculate the relative Frobenius reconstruction error."""
    denominator = np.linalg.norm(original)

    if denominator == 0:
        raise ValueError("The original matrix must have a nonzero norm.")

    return np.linalg.norm(original - reconstructed) / denominator
