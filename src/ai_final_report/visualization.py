
"""Visualization functions for SVD analysis."""

import matplotlib.pyplot as plt
import numpy as np


def plot_image(image, title, save_path=None):
    """Display and optionally save an image."""
    fig, ax = plt.subplots()

    if image.ndim == 2:
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(np.clip(image, 0, 1))

    ax.set_title(title)
    ax.axis("off")

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_singular_values(s, save_path=None):
    """Plot singular values."""
    fig, ax = plt.subplots()

    components = np.arange(1, len(s) + 1)

    ax.plot(components, s)
    ax.set_xlabel("Component")
    ax.set_ylabel("Singular value")
    ax.set_title("Singular values")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300)

    return fig


def plot_contribution_ratio(ratios, save_path=None):
    """Plot individual and cumulative contribution ratios."""
    fig, ax = plt.subplots()

    components = np.arange(1, len(ratios) + 1)
    cumulative = np.cumsum(ratios)

    ax.bar(
        components,
        ratios * 100,
        label="Individual contribution",
    )

    ax.plot(
        components,
        cumulative * 100,
        label="Cumulative contribution",
        color="orange",
    )

    ax.set_xlabel("Component")
    ax.set_ylabel("Contribution ratio (%)")
    ax.set_title("SVD contribution ratios")
    ax.legend()

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300)

    return fig
