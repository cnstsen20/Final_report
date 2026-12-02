
"""Tests for image preprocessing functions."""

import numpy as np

from ai_final_report.image import (
    convert_to_grayscale,
    normalize_image,
)


def test_normalize_image() -> None:
    """Check whether pixel values are normalized to 0-1."""
    image = np.array([0, 128, 255], dtype=np.uint8)

    result = normalize_image(image)

    expected = np.array([0.0, 128 / 255, 1.0])

    np.testing.assert_allclose(result, expected)


def test_normalize_image_dtype() -> None:
    """Check the data type of the normalized image."""
    image = np.array([0, 255], dtype=np.uint8)

    result = normalize_image(image)

    assert result.dtype == np.float64


def test_convert_to_grayscale_shape() -> None:
    """Check the shape of the grayscale image."""
    image = np.ones((2, 3, 3), dtype=np.float64)

    result = convert_to_grayscale(image)

    assert result.shape == (2, 3)


def test_convert_to_grayscale_values() -> None:
    """Check the grayscale conversion of RGB pixels."""
    image = np.array(
        [[[1.0, 0.0, 0.0],
          [0.0, 1.0, 0.0],
          [0.0, 0.0, 1.0]]]
    )

    result = convert_to_grayscale(image)

    expected = np.array(
        [[0.2126, 0.7152, 0.0722]]
    )

    np.testing.assert_allclose(result, expected)
