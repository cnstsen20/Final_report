
"""Image loading and preprocessing functions."""

import numpy as np
from scipy.datasets import face


def load_image():
    """Load the sample RGB image."""
    return face()


def normalize_image(image):
    """Normalize pixel values from 0-255 to 0-1."""
    return image / 255.0


def convert_to_grayscale(image):
    """Convert an RGB image to grayscale."""
    weights = np.array([0.2126, 0.7152, 0.0722])
    return image @ weights
