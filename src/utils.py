"""
utils.py
--------
Miscellaneous EDA and visualisation utilities.

Functions
---------
count_per_class      Count images per class folder.
collect_resolutions  Sample image sizes from a directory tree.
collect_blur_scores  Compute Laplacian variance (blur score) per image.
show_class_grid      Display a grid of sample images for one class.
"""

import pathlib

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def count_per_class(root):
    """Return {class_id: image_count} for all numeric class subdirectories.

    Parameters
    ----------
    root : str or Path

    Returns
    -------
    dict[int, int]
    """
    root = pathlib.Path(root)
    counts = {}
    dirs = [d for d in root.iterdir() if d.is_dir() and d.name.isdigit()]
    for class_dir in sorted(dirs, key=lambda p: int(p.name)):
        counts[int(class_dir.name)] = len(list(class_dir.glob("*.jpg")))
    return counts


def collect_resolutions(root, max_samples: int = 1000):
    """Sample up to max_samples images and return their (width, height) sizes.

    Parameters
    ----------
    root        : str or Path
    max_samples : int

    Returns
    -------
    list[tuple[int, int]]
    """
    root = pathlib.Path(root)
    sizes = []
    for class_dir in root.iterdir():
        if not class_dir.is_dir():
            continue
        for img_path in class_dir.glob("*.jpg"):
            if len(sizes) >= max_samples:
                return sizes
            try:
                with Image.open(img_path) as im:
                    sizes.append(im.size)
            except Exception:
                pass
    return sizes


def collect_blur_scores(root, max_samples: int = 1000):
    """Sample images and compute Laplacian variance (blur score) per image.

    Higher variance means a sharper image.

    Parameters
    ----------
    root        : str or Path
    max_samples : int

    Returns
    -------
    scores : list[float]
    paths  : list[Path]
    """
    root = pathlib.Path(root)
    scores = []
    paths = []
    for class_dir in root.iterdir():
        if not class_dir.is_dir():
            continue
        for img_path in class_dir.glob("*.jpg"):
            if len(scores) >= max_samples:
                return scores, paths
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                var = cv2.Laplacian(gray, cv2.CV_64F).var()
                scores.append(var)
                paths.append(img_path)
            except Exception:
                pass
    return scores, paths


def show_class_grid(class_id: int, root, n: int = 6):
    """Display a 2x3 grid of sample images for a given class.

    Parameters
    ----------
    class_id : int
    root     : str or Path  Training directory root.
    n        : int          Number of images to show (max 6).
    """
    class_dir = pathlib.Path(root) / str(class_id)
    img_paths = list(class_dir.glob("*.jpg"))[:n]
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    axes = axes.flatten()
    for ax, p in zip(axes, img_paths):
        ax.imshow(np.array(Image.open(p)))
        ax.axis("off")
    for ax in axes[len(img_paths):]:
        ax.axis("off")
    plt.suptitle(f"Class {class_id} (train)")
    plt.tight_layout()
    plt.show()
