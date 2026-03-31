"""
trainer.py
----------
Core training and evaluation routines.

Functions
---------
train_epoch   One training pass with optional Mixup / CutMix.
validate      Evaluation pass returning loss and accuracy.
predict_probs Forward pass returning softmax probabilities (used by Cleanlab).
mixup_data    Mixup augmentation helper.
cutmix_data   CutMix augmentation helper.
"""

import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import NUM_CLASSES, NUM_WORKERS

# Mixed-precision scaler; no-op on CPU
scaler = torch.cuda.amp.GradScaler()


# ---------------------------------------------------------------------------
# Augmentation helpers
# ---------------------------------------------------------------------------

def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
    """Return mixed inputs, paired labels, and the mixing coefficient."""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam


def cutmix_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    """Return CutMix-blended inputs, paired labels, and effective lambda."""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    _, _, H, W = x.shape
    cut_rat = np.sqrt(1 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    x = x.clone()
    x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    return x, y, y[idx], lam


# ---------------------------------------------------------------------------
# Training / validation
# ---------------------------------------------------------------------------

def train_epoch(model, loader, criterion, optimizer, device,
                use_mixup: bool = False):
    """Run one training epoch.

    Parameters
    ----------
    model      : nn.Module
    loader     : DataLoader
    criterion  : loss function
    optimizer  : torch optimizer
    device     : torch.device
    use_mixup  : bool  Apply Mixup or CutMix when True.

    Returns
    -------
    (avg_loss, accuracy) : tuple[float, float]
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            if use_mixup:
                if random.random() < 0.5:
                    images, y_a, y_b, lam = mixup_data(
                        images, labels, alpha=0.4
                    )
                else:
                    images, y_a, y_b, lam = cutmix_data(
                        images, labels, alpha=1.0
                    )
                out = model(images)
                loss = (
                    lam * criterion(out, y_a)
                    + (1 - lam) * criterion(out, y_b)
                )
            else:
                out = model(images)
                loss = criterion(out, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        _, pred = out.max(1)
        total += labels.size(0)
        correct += pred.eq(labels).sum().item()

    return total_loss / len(loader), correct / total


def validate(model, loader, criterion, device):
    """Run one validation pass.

    Returns
    -------
    (avg_loss, accuracy) : tuple[float, float]
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Val", leave=False):
            images = images.to(device)
            labels = labels.to(device)
            out = model(images)
            loss = criterion(out, labels)
            total_loss += loss.item()
            _, pred = out.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()

    return total_loss / len(loader), correct / total


def predict_probs(model, dataset, device, batch_size: int = 64):
    """Run inference over dataset and return softmax probability matrix.

    Parameters
    ----------
    model      : nn.Module  (already on device, in eval mode after call)
    dataset    : Dataset
    device     : torch.device
    batch_size : int

    Returns
    -------
    np.ndarray of shape (N, NUM_CLASSES), float32, in dataset index order.
    Used to supply pred_probs to Cleanlab.
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    probs_out = np.zeros((len(dataset), NUM_CLASSES), dtype=np.float32)
    model.eval()
    start = 0

    with torch.no_grad():
        for images, _ in tqdm(loader, desc="Predict pred_probs"):
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            end = start + probs.shape[0]
            probs_out[start:end] = probs
            start = end

    return probs_out
