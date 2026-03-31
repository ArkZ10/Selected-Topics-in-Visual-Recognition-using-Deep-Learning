"""
main02_inference.py
-------------------
Two tasks:

1. TTA Inference
   Load the best checkpoint, run N_TTA stochastic passes plus one
   deterministic pass, and write test_predictions.csv.

2. t-SNE Visualisation
   Extract 2048-d avgpool embeddings from the validation set via a
   forward hook and project them to 2D with t-SNE.

Usage
-----
    python main02_inference.py              # both tasks
    python main02_inference.py --mode inference
    python main02_inference.py --mode tsne
"""

import argparse
import csv
import pathlib

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from src.config import (
    BATCH_SIZE,
    CHECKPOINT_PATH,
    N_TTA,
    NUM_CLASSES,
    NUM_WORKERS,
    TEST_DIR,
    VAL_DIR,
    set_seed,
)
from src.datamodule import (
    TestImageFolder,
    make_loader,
    remap_imagefolder_labels,
)
from src.model import build_model
from src.transforms import embed_tf, tta_tf, val_test_tf


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _single_pass(model, transform, device):
    """One inference pass over the test set.

    Returns
    -------
    probs      : np.ndarray, shape (N, NUM_CLASSES)
    filenames  : list[str]
    """
    loader = DataLoader(
        TestImageFolder(str(TEST_DIR), transform=transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    all_probs = []
    all_names = []
    with torch.no_grad():
        for images, names in loader:
            images = images.to(device)
            probs = F.softmax(model(images), dim=1).cpu().numpy()
            all_probs.append(probs)
            all_names.extend(names)
    return np.vstack(all_probs), all_names


def run_inference(device):
    """Run TTA inference and save test_predictions.csv."""
    model = build_model(NUM_CLASSES).to(device)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint: {CHECKPOINT_PATH}")

    # Pass 0: deterministic center-crop
    avg_probs, file_names = _single_pass(model, val_test_tf, device)

    # Passes 1..N_TTA: stochastic augmentation
    for _ in tqdm(range(N_TTA), desc="TTA passes"):
        probs, _ = _single_pass(model, tta_tf, device)
        avg_probs += probs

    avg_probs /= N_TTA + 1
    pred_classes = avg_probs.argmax(axis=1).tolist()

    out_path = pathlib.Path("test_predictions.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "class"])
        writer.writerows(zip(file_names, pred_classes))

    print(f"Saved {out_path} ({len(pred_classes)} rows)")


# ---------------------------------------------------------------------------
# t-SNE
# ---------------------------------------------------------------------------

def _extract_embeddings(model, dataset, device):
    """Extract 2048-d avgpool embeddings via a forward hook.

    Returns
    -------
    embeddings : np.ndarray, shape (N, 2048)
    labels     : np.ndarray, shape (N,)
    """
    embeddings_list = []
    labels_list = []

    def _hook(module, input, output):
        embeddings_list.append(
            output.squeeze(-1).squeeze(-1).cpu().numpy()
        )

    hook = model.avgpool.register_forward_hook(_hook)
    loader = make_loader(dataset, shuffle=False)

    with torch.no_grad():
        for images, labels in loader:
            model(images.to(device))
            labels_list.append(labels.numpy())

    hook.remove()
    return np.vstack(embeddings_list), np.concatenate(labels_list)


def _plot_tsne(coords, labels, save_path="tsne_cloud.png"):
    """Scatter plot of t-SNE coordinates coloured by class label."""
    fig, ax = plt.subplots(figsize=(14, 11))
    cmap = cm.get_cmap("tab20", NUM_CLASSES)
    colors = cmap(labels / NUM_CLASSES)

    ax.scatter(
        coords[:, 0], coords[:, 1],
        c=colors, s=6, alpha=0.55, linewidths=0, rasterized=True,
    )

    for cls in range(NUM_CLASSES):
        mask = labels == cls
        if mask.sum() == 0:
            continue
        cx = coords[mask, 0].mean()
        cy = coords[mask, 1].mean()
        ax.text(
            cx, cy, str(cls),
            fontsize=6, ha="center", va="center",
            fontweight="bold", color="black",
            bbox=dict(
                boxstyle="round,pad=0.15",
                facecolor=cmap(cls / NUM_CLASSES),
                alpha=0.55,
                edgecolor="none",
            ),
        )

    ax.set_title("t-SNE  100 image classes", fontsize=14, pad=12)
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    ax.tick_params(
        left=False, bottom=False, labelleft=False, labelbottom=False
    )
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved t-SNE plot to {save_path}")
    plt.show()


def run_tsne(device):
    """Extract val-set embeddings and plot t-SNE."""
    model = build_model(NUM_CLASSES).to(device)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_ds = remap_imagefolder_labels(
        datasets.ImageFolder(str(VAL_DIR), transform=embed_tf)
    )

    print("Extracting embeddings...")
    embeddings, labels = _extract_embeddings(model, val_ds, device)
    np.save("tsne_embeddings.npy", embeddings)
    np.save("tsne_labels.npy", labels)

    print(f"Running t-SNE on {embeddings.shape} ...")
    tsne = TSNE(
        n_components=2,
        perplexity=40,
        n_iter=1000,
        init="pca",
        learning_rate="auto",
        random_state=42,
        verbose=1,
    )
    coords = tsne.fit_transform(embeddings)
    np.save("tsne_coords.npy", coords)

    _plot_tsne(coords, labels)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    parser = argparse.ArgumentParser(
        description="Inference and t-SNE visualisation"
    )
    parser.add_argument(
        "--mode",
        choices=["inference", "tsne", "both"],
        default="both",
        help="Which task to run (default: both)",
    )
    args = parser.parse_args()

    if args.mode in ("inference", "both"):
        print("\n=== TTA Inference ===")
        run_inference(device)

    if args.mode in ("tsne", "both"):
        print("\n=== t-SNE Visualisation ===")
        run_tsne(device)


if __name__ == "__main__":
    main()
