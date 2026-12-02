"""Run the SVD image compression analysis."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ai_final_report.image import (
    convert_to_grayscale,
    load_image,
    normalize_image,
)
from ai_final_report.results import (
    save_config,
    save_metrics,
    save_singular_values,
)
from ai_final_report.svd import (
    calculate_explained_variance,
    calculate_reconstruction_error,
    compute_svd,
    reconstruct_image,
)
from ai_final_report.visualization import (
    plot_contribution_ratio,
    plot_image,
    plot_singular_values,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="SVD image compression analysis.")

    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Number of singular components (default: 10).",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for analysis results.",
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures without displaying them.",
    )

    return parser.parse_args()


def main() -> None:
    # 1. Set analysis parameters
    args = parse_args()
    k = args.k

    output_dir = args.output_dir / f"k_{k}"

    # 2. Load and preprocess the image
    image = normalize_image(load_image())
    gray_image = convert_to_grayscale(image)

    if not 1 <= k <= min(gray_image.shape):
        raise SystemExit(f"k must be between 1 and {min(gray_image.shape)}.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # 3. Compute SVD
    U, s, Vt = compute_svd(gray_image)

    # 4. Reconstruct the grayscale image
    reconstructed = reconstruct_image(U, s, Vt, k)

    # 5. Calculate evaluation metrics
    ratios = calculate_explained_variance(s)
    cumulative = np.cumsum(ratios)

    error = calculate_reconstruction_error(gray_image, reconstructed)

    # 6. Reconstruct the color image
    channels = []

    for channel in range(3):
        U_c, s_c, Vt_c = compute_svd(image[:, :, channel])
        reconstructed_c = reconstruct_image(U_c, s_c, Vt_c, k)
        channels.append(reconstructed_c)

    reconstructed_color = np.stack(channels, axis=-1)

    # 7. Visualize and save the results
    plot_image(
        image,
        "Original color image",
        output_dir / "original_color.png",
    )

    plot_image(
        gray_image,
        "Original grayscale image",
        output_dir / "original_grayscale.png",
    )

    plot_image(
        reconstructed,
        f"Reconstructed grayscale image (k={k})",
        output_dir / f"reconstructed_grayscale_k{k}.png",
    )

    plot_image(
        reconstructed_color,
        f"Reconstructed color image (k={k})",
        output_dir / f"reconstructed_color_k{k}.png",
    )

    plot_singular_values(
        s,
        output_dir / "singular_values.png",
    )

    plot_contribution_ratio(
        ratios,
        output_dir / "contribution_ratios.png",
    )
    # Save numerical results and analysis settings
    save_singular_values(
        s,
        ratios,
        output_dir / "singular_values.csv",
    )

    save_metrics(
        k,
        float(cumulative[k - 1]),
        error,
        output_dir / "metrics.csv",
    )

    save_config(
        k,
        image.shape,
        args.no_show,
        output_dir / "config.json",
    )
    # 8. Print evaluation results
    print(f"Image shape: {gray_image.shape}")
    print(f"Number of components: {k}")
    print(f"Cumulative contribution: {cumulative[k - 1] * 100:.4f}%")
    print(f"Relative reconstruction error: {error:.6f}")
    print(f"Results saved to: {output_dir.resolve()}")

    if not args.no_show:
        plt.show()

    plt.close("all")


if __name__ == "__main__":
    main()
