"""
main01_training.py
------------------
Full two-stage training pipeline.

Stage 1 - Baseline
    Train ResNet-152+SE for BASELINE_EPOCHS to produce predicted
    probabilities over the full training set.

Cleanlab
    Use those probabilities to identify and remove mislabeled samples
    via Confident Learning (find_label_issues).

Stage 2 - Final model
    Train on the cleaned, oversampled dataset for up to EPOCHS epochs
    with a two-phase LR schedule, Mixup/CutMix, and early stopping.

Usage
-----
    # Fresh run
    python main01_training.py

    # Resume from checkpoint (set RESUME = True in src/config.py first)
    python main01_training.py
"""

import gc

import cleanlab.dataset
import numpy as np
import torch
import torch.nn as nn
from cleanlab.count import compute_confident_joint, num_label_issues
from cleanlab.filter import find_label_issues
from torch.optim.lr_scheduler import LinearLR, SequentialLR
from torchvision import datasets

from src.config import (
    BASELINE_CKPT,
    BASELINE_EPOCHS,
    BATCH_SIZE,
    BLUR_THRESHOLD,
    CHECKPOINT_PATH,
    EARLY_STOP_PATIENCE,
    EPOCHS,
    FREEZE_EPOCHS,
    NUM_CLASSES,
    NUM_WORKERS,
    RESUME,
    RESUME_CKPT_PATH,
    RESUME_IDX_PATH,
    TARGET_PER_CLASS,
    TRAIN_DIR,
    VAL_DIR,
    set_seed,
)
from src.datamodule import (
    CleanFilteredDataset,
    OversampledDataset,
    make_loader,
    remap_imagefolder_labels,
)
from src.model import build_model
from src.trainer import predict_probs, train_epoch, validate
from src.transforms import train_tf, val_test_tf


def run_baseline(device, train_ds_train, train_ds_for_pred, val_loader):
    """Train baseline model, run Cleanlab, return keep_indices."""
    baseline_ds = OversampledDataset(
        train_ds_train,
        target_per_class=TARGET_PER_CLASS,
        blur_threshold=BLUR_THRESHOLD,
    )
    baseline_loader = make_loader(baseline_ds, shuffle=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    model = build_model(NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=5e-4, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    print(f"\nTraining baseline model (epochs={BASELINE_EPOCHS})")
    best_val_acc = 0.0

    for epoch in range(BASELINE_EPOCHS):
        _, train_acc = train_epoch(
            model, baseline_loader, criterion, optimizer, device
        )
        _, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step(val_acc)
        print(
            f"[Baseline] epoch {epoch + 1}/{BASELINE_EPOCHS} "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch},
                BASELINE_CKPT,
            )

    ckpt = torch.load(BASELINE_CKPT, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pred_probs_arr = predict_probs(model, train_ds_for_pred, device)
    train_labels = np.array(
        [label for _, label in train_ds_for_pred.samples], dtype=int
    )

    # --- Cleanlab label analysis ---
    health = cleanlab.dataset.overall_label_health_score(
        labels=train_labels, pred_probs=pred_probs_arr, verbose=True
    )
    print(f"Overall label health score: {health:.4f}")

    issues_idx = find_label_issues(
        labels=train_labels,
        pred_probs=pred_probs_arr,
        filter_by="both",
        return_indices_ranked_by="self_confidence",
        rank_by_kwargs={"adjust_pred_probs": True},
    )
    n_est = num_label_issues(
        labels=train_labels, pred_probs=pred_probs_arr
    )
    print(f"Workflow 7.2 flagged {len(issues_idx)} label issues")
    print(f"Workflow 7.3 estimates {n_est} label issues")

    cj = compute_confident_joint(
        labels=train_labels, pred_probs=pred_probs_arr
    )
    overlapping = cleanlab.dataset.find_overlapping_classes(
        labels=train_labels,
        confident_joint=cj,
        class_names=train_ds_for_pred.classes,
    )
    print("\nTop confused class pairs:")
    print(overlapping.head(10).to_string(index=False))

    keep_mask = np.ones(len(train_labels), dtype=bool)
    keep_mask[issues_idx] = False
    keep_indices = np.where(keep_mask)[0]
    np.save("keep_indices.npy", keep_indices)
    print(
        f"\nKeeping {len(keep_indices)} / {len(train_labels)} samples "
        "after Cleanlab filtering"
    )

    del model
    torch.cuda.empty_cache()
    gc.collect()
    return keep_indices


def train_final(device, train_ds_train, val_loader, keep_indices,
                resume_ckpt=None, start_epoch=0):
    """Train the final model on the cleaned dataset."""
    clean_ds = CleanFilteredDataset(train_ds_train, keep_indices)
    oversampled = OversampledDataset(
        clean_ds,
        target_per_class=TARGET_PER_CLASS,
        blur_threshold=BLUR_THRESHOLD,
    )
    train_loader = make_loader(oversampled, shuffle=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    if resume_ckpt:
        model = build_model(NUM_CLASSES).to(device)
        model.load_state_dict(resume_ckpt["model_state_dict"])
        print(f"Resumed from epoch {start_epoch}")
        for param in model.parameters():
            param.requires_grad = True
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-5, weight_decay=0.01
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=60, eta_min=1e-7
        )
        _, best_val_acc = validate(model, val_loader, criterion, device)
        print(f"Best val_acc from checkpoint: {best_val_acc:.4f}")
    else:
        model = build_model(NUM_CLASSES).to(device)
        for name, param in model.named_parameters():
            param.requires_grad = "fc" in name
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-3,
            weight_decay=0.05,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3
        )
        best_val_acc = 0.0

    epochs_no_improve = 0

    for epoch in range(start_epoch, EPOCHS):
        # Unfreeze full backbone after FREEZE_EPOCHS (fresh run only)
        if not RESUME and epoch == FREEZE_EPOCHS:
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=5e-5, weight_decay=0.05
            )
            warmup = LinearLR(
                optimizer, start_factor=0.1, end_factor=1.0, total_iters=5
            )
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=EPOCHS - FREEZE_EPOCHS - 5,
                eta_min=1e-6,
            )
            scheduler = SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[5]
            )
            epochs_no_improve = 0
            print(
                f"  [epoch {epoch + 1}] backbone unfrozen, "
                "cosine LR started"
            )

        # Disable Mixup/CutMix in the last 20 epochs
        mixup_cutoff = EPOCHS - 20
        use_mixup = (
            (RESUME or epoch >= FREEZE_EPOCHS) and epoch < mixup_cutoff
        )

        _, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device,
            use_mixup=use_mixup,
        )
        _, val_acc = validate(model, val_loader, criterion, device)

        if not RESUME and epoch < FREEZE_EPOCHS:
            scheduler.step(val_acc)
        elif RESUME:
            scheduler.step(epoch - start_epoch)
        else:
            scheduler.step()

        stage = "finetune" if (RESUME or epoch >= FREEZE_EPOCHS) else "frozen"
        print(
            f"epoch {epoch + 1}/{EPOCHS} [{stage}] "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch},
                CHECKPOINT_PATH,
            )
            print("  (best model saved)")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= EARLY_STOP_PATIENCE:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    print(f"\nTraining complete. Best val_acc: {best_val_acc:.4f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")


def main():
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if torch.cuda.is_available():
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | "
            f"PyTorch: {torch.__version__} | "
            f"CUDA: {torch.version.cuda}"
        )

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # --- Load datasets ---
    val_ds = remap_imagefolder_labels(
        datasets.ImageFolder(str(VAL_DIR), transform=val_test_tf)
    )
    val_loader = make_loader(val_ds, shuffle=False)

    if not RESUME:
        train_ds_for_pred = remap_imagefolder_labels(
            datasets.ImageFolder(str(TRAIN_DIR), transform=val_test_tf)
        )
        train_ds_train = remap_imagefolder_labels(
            datasets.ImageFolder(str(TRAIN_DIR), transform=train_tf)
        )
        keep_indices = run_baseline(
            device, train_ds_train, train_ds_for_pred, val_loader
        )
        train_final(device, train_ds_train, val_loader, keep_indices)
    else:
        keep_indices = np.load(RESUME_IDX_PATH)
        train_ds_train = remap_imagefolder_labels(
            datasets.ImageFolder(str(TRAIN_DIR), transform=train_tf)
        )
        ckpt = torch.load(RESUME_CKPT_PATH, map_location=device)
        start_epoch = ckpt["epoch"] + 1
        train_final(
            device, train_ds_train, val_loader, keep_indices,
            resume_ckpt=ckpt, start_epoch=start_epoch,
        )


if __name__ == "__main__":
    main()
