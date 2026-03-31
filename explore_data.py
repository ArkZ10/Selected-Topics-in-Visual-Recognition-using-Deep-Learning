"""
explore_data.py
---------------
Exploratory data analysis for the training dataset.

Produces
--------
class_distribution.png     Train vs val sample counts per class.
resolution_distribution.png Resolution scatter and histograms.
blur_distribution.png       Laplacian variance (blur score) histogram.
Sample grids                Displayed inline for classes 0, 50, and 99.

Usage
-----
    python explore_data.py
"""

import matplotlib.pyplot as plt
import numpy as np

from src.config import TRAIN_DIR, VAL_DIR
from src.utils import (
    collect_blur_scores,
    collect_resolutions,
    count_per_class,
    show_class_grid,
)


def plot_class_distribution(train_counts, val_counts):
    """Bar chart comparing train and val sample counts per class."""
    classes = sorted(train_counts.keys())
    train_vals = [train_counts[c] for c in classes]
    val_vals = [val_counts[c] for c in classes]
    x = np.arange(len(classes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(x - width / 2, train_vals, width, label="Train")
    ax.bar(x + width / 2, val_vals, width, label="Val")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title("Train vs Val samples per class")
    ax.legend()
    ax.set_xticks(x[::10])
    ax.set_xticklabels(classes[::10])
    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=150)
    plt.show()
    print("Saved class_distribution.png")


def plot_resolutions(resolutions):
    """Scatter plot and histograms of image widths and heights."""
    widths = [w for w, _ in resolutions]
    heights = [h for _, h in resolutions]

    print(f"Sample size: {len(resolutions)}")
    print(
        f"Width  - min: {min(widths)}  max: {max(widths)}  "
        f"mean: {np.mean(widths):.1f}  std: {np.std(widths):.1f}"
    )
    print(
        f"Height - min: {min(heights)}  max: {max(heights)}  "
        f"mean: {np.mean(heights):.1f}  std: {np.std(heights):.1f}"
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].scatter(widths, heights, alpha=0.3, s=5)
    axes[0].set_xlabel("Width")
    axes[0].set_ylabel("Height")
    axes[0].set_title("Resolution scatter")
    axes[1].hist(widths, bins=50, edgecolor="black", alpha=0.7)
    axes[1].set_xlabel("Width")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Width distribution")
    axes[2].hist(heights, bins=50, edgecolor="black", alpha=0.7)
    axes[2].set_xlabel("Height")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Height distribution")
    plt.tight_layout()
    plt.savefig("resolution_distribution.png", dpi=150)
    plt.show()
    print("Saved resolution_distribution.png")


def plot_blur_distribution(blur_scores):
    """Histogram of Laplacian variance (blur score) across sampled images."""
    print(f"Blur sample size: {len(blur_scores)}")
    print(
        f"Laplacian variance - min: {min(blur_scores):.2f}  "
        f"max: {max(blur_scores):.2f}  mean: {np.mean(blur_scores):.2f}"
    )

    plt.figure(figsize=(8, 4))
    plt.hist(blur_scores, bins=50, edgecolor="black", alpha=0.7)
    plt.xlabel("Laplacian variance (blur score)")
    plt.ylabel("Count")
    plt.title("Blur score distribution")
    plt.tight_layout()
    plt.savefig("blur_distribution.png", dpi=150)
    plt.show()
    print("Saved blur_distribution.png")

    p5 = np.percentile(blur_scores, 5)
    p95 = np.percentile(blur_scores, 95)
    print(f"5th  percentile (low-blur  threshold): {p5:.2f}")
    print(f"95th percentile (high-blur threshold): {p95:.2f}")


def main():
    # Class distribution
    print("=== Class distribution ===")
    train_counts = count_per_class(TRAIN_DIR)
    val_counts = count_per_class(VAL_DIR)
    t_vals = list(train_counts.values())
    print(f"Train total: {sum(t_vals)}")
    print(f"Val total:   {sum(val_counts.values())}")
    print(
        f"Train per class - min: {min(t_vals)}  max: {max(t_vals)}  "
        f"mean: {np.mean(t_vals):.1f}"
    )
    plot_class_distribution(train_counts, val_counts)

    # Image resolution
    print("\n=== Image resolution ===")
    resolutions = collect_resolutions(TRAIN_DIR, max_samples=1000)
    plot_resolutions(resolutions)

    # Blur scores
    print("\n=== Blur scores ===")
    blur_scores, _ = collect_blur_scores(TRAIN_DIR, max_samples=1000)
    plot_blur_distribution(blur_scores)

    # Sample image grids
    print("\n=== Sample image grids ===")
    for class_id in [0, 50, 99]:
        show_class_grid(class_id, TRAIN_DIR)


if __name__ == "__main__":
    main()
