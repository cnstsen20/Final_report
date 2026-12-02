"""Functions for saving SVD analysis results."""

import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def save_singular_values(
    s: NDArray[np.float64],
    ratios: NDArray[np.float64],
    save_path: Path,
) -> None:
    """Save singular values and contribution ratios to CSV."""
    cumulative = np.cumsum(ratios)

    with save_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "component",
                "singular_value",
                "contribution_ratio",
                "cumulative_contribution_ratio",
            ]
        )

        for i in range(len(s)):
            writer.writerow(
                [
                    i + 1,
                    s[i],
                    ratios[i],
                    cumulative[i],
                ]
            )


def save_metrics(
    k: int,
    cumulative_ratio: float,
    reconstruction_error: float,
    save_path: Path,
) -> None:
    """Save evaluation metrics to CSV."""
    with save_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "k",
                "cumulative_contribution_ratio",
                "relative_reconstruction_error",
            ]
        )

        writer.writerow(
            [
                k,
                cumulative_ratio,
                reconstruction_error,
            ]
        )


def save_config(
    k: int,
    image_shape: tuple[int, ...],
    no_show: bool,
    save_path: Path,
) -> None:
    """Save analysis settings and software versions."""
    config = {
        "k": k,
        "dataset": "scipy.datasets.face",
        "image_shape": list(image_shape),
        "metrics_target": "grayscale",
        "normalization": "divide_by_255",
        "grayscale_weights": [0.2126, 0.7152, 0.0722],
        "svd_full_matrices": False,
        "no_show": no_show,
        "python_version": platform.python_version(),
        "numpy_version": version("numpy"),
        "scipy_version": version("scipy"),
        "matplotlib_version": version("matplotlib"),
    }

    with save_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)
