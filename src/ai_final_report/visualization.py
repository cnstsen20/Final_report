

"""Visualization functions for SVD analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray


def plot_image(
    image: NDArray[np.float64],
    title: str,
    save_path: str | Path | None = None,
) -> Figure:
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


def plot_singular_values(
    s: NDArray[np.float64],
    save_path: str | Path | None = None,
) -> Figure:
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


def plot_contribution_ratio(
    ratios: NDArray[np.float64],
    save_path: str | Path | None = None,
) -> Figure:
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
