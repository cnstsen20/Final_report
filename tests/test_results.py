"""Tests for saving SVD analysis results."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from ai_final_report.results import (
    save_config,
    save_metrics,
    save_singular_values,
)


def test_save_singular_values(tmp_path: Path) -> None:
    """Check whether singular values are saved correctly."""
    s = np.array([4.0, 3.0])
    ratios = np.array([0.64, 0.36])

    save_path = tmp_path / "singular_values.csv"

    save_singular_values(s, ratios, save_path)

    assert save_path.exists()

    with save_path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert int(rows[0]["component"]) == 1
    assert float(rows[0]["singular_value"]) == pytest.approx(4.0)
    assert float(rows[0]["contribution_ratio"]) == pytest.approx(0.64)
    assert float(rows[1]["cumulative_contribution_ratio"]) == pytest.approx(1.0)


def test_save_metrics(tmp_path: Path) -> None:
    """Check whether evaluation metrics are saved correctly."""
    save_path = tmp_path / "metrics.csv"

    save_metrics(1, 0.64, 0.6, save_path)

    assert save_path.exists()

    with save_path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert int(rows[0]["k"]) == 1
    assert float(rows[0]["cumulative_contribution_ratio"]) == pytest.approx(0.64)
    assert float(rows[0]["relative_reconstruction_error"]) == pytest.approx(0.6)


def test_save_config(tmp_path: Path) -> None:
    """Check whether analysis settings are saved correctly."""
    save_path = tmp_path / "config.json"

    save_config(10, (768, 1024, 3), True, save_path)

    assert save_path.exists()

    with save_path.open(encoding="utf-8") as file:
        config = json.load(file)

    assert config["k"] == 10
    assert config["image_shape"] == [768, 1024, 3]
    assert config["dataset"] == "scipy.datasets.face"
    assert config["metrics_target"] == "grayscale"
    assert config["no_show"] is True
    assert config["svd_full_matrices"] is False
    assert "python_version" in config
    assert "numpy_version" in config
    assert "scipy_version" in config
    assert "matplotlib_version" in config
