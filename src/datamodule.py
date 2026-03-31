"""
datamodule.py
-------------
Dataset classes and DataLoader utilities.

Classes
-------
TestImageFolder       Flat folder of unlabelled .jpg test images.
CleanFilteredDataset  Wraps ImageFolder keeping only Cleanlab-approved indices.
OversampledDataset    Blur-filtered oversampling to balance class counts.

Functions
---------
remap_imagefolder_labels  Fix ImageFolder string-sort for numeric folder names.
make_loader               Convenience wrapper around DataLoader.
"""

import pathlib

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets

from src.config import BATCH_SIZE, NUM_CLASSES, NUM_WORKERS


def remap_imagefolder_labels(ds):
    """
    Fix ImageFolder label ordering for numeric folder names.

    ImageFolder sorts folders as strings: "0","1","10","11",...
    This function remaps every sample label to int(folder_name) so
    class IDs match the folder names as integers (0-99).
    """
    new_samples = [
        (path, int(pathlib.Path(path).parent.name))
        for path, _ in ds.samples
    ]
    ds.samples = new_samples
    ds.targets = [s[1] for s in new_samples]
    return ds


class TestImageFolder(torch.utils.data.Dataset):
    """Flat folder of unlabelled .jpg test images.

    Returns (image_tensor, filename) pairs.
    """

    def __init__(self, root, transform=None):
        self.root = pathlib.Path(root)
        self.paths = sorted(self.root.glob("*.jpg"))
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, path.name


class CleanFilteredDataset(torch.utils.data.Dataset):
    """Wrap a base ImageFolder keeping only Cleanlab-approved indices."""

    def __init__(self, base_ds, keep_indices):
        self.base_ds = base_ds
        self.keep_indices = [int(i) for i in keep_indices]
        self.samples = [base_ds.samples[i] for i in self.keep_indices]

    def __len__(self):
        return len(self.keep_indices)

    def __getitem__(self, idx):
        return self.base_ds[self.keep_indices[idx]]


class OversampledDataset(torch.utils.data.Dataset):
    """Blur-filtered oversampling dataset.

    Steps:
    1. Discard images with Laplacian variance < blur_threshold.
    2. Oversample remaining images so each class has target_per_class
       samples.
    """

    def __init__(self, base_ds, target_per_class=1500,
                 blur_threshold=20.0):
        self.base_ds = base_ds

        good_indices = []
        good_targets = []

        for idx, (path, label) in enumerate(base_ds.samples):
            img = cv2.imread(str(path))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            var = cv2.Laplacian(gray, cv2.CV_64F).var()
            if var >= blur_threshold:
                good_indices.append(idx)
                good_targets.append(int(label))

        class_counts = np.bincount(good_targets, minlength=NUM_CLASSES)
        multipliers = [
            max(1, target_per_class // c) if c > 0 else 0
            for c in class_counts
        ]

        self.indices = []
        for idx in good_indices:
            _, label = base_ds.samples[idx]
            self.indices.extend([idx] * multipliers[int(label)])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        img, label = self.base_ds[idx]
        return img, int(label)


def make_loader(dataset, shuffle=False, batch_size=BATCH_SIZE,
                num_workers=NUM_WORKERS):
    """Return a DataLoader with pin_memory enabled."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
