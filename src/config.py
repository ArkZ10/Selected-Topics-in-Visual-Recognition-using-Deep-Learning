"""
config.py
---------
Central configuration: all paths and hyperparameters in one place.
Edit DATA_ROOT and the RESUME_* paths before running on a new machine.
"""

import pathlib
import random

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_ROOT = pathlib.Path(
    "/kaggle/input/datasets/yefthajoshua/dataset-hw1/data"
)
TRAIN_DIR = DATA_ROOT / "train"
VAL_DIR = DATA_ROOT / "val"
TEST_DIR = DATA_ROOT / "test"

CHECKPOINT_PATH = pathlib.Path(
    "/kaggle/working/checkpoints/best_cleanlab.pt"
)
BASELINE_CKPT = pathlib.Path("baseline_cleanlab.pt")

# Resume settings — set RESUME = True to continue from a saved checkpoint.
RESUME = False
RESUME_CKPT_PATH = pathlib.Path(
    "/kaggle/input/datasets/yefthajoshua/checkpoint-model/best_cleanlabb.pt"
)
RESUME_IDX_PATH = pathlib.Path(
    "/kaggle/input/datasets/yefthajoshua/checkpoint-model/keep_indicess.npy"
)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
NUM_CLASSES = 100
TARGET_PER_CLASS = 1500
BLUR_THRESHOLD = 20.0

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4
BASELINE_EPOCHS = 10
EPOCHS = 120
EARLY_STOP_PATIENCE = 25
FREEZE_EPOCHS = 5
N_TTA = 10
SEED = 42


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
