# ResNet-152 + Cleanlab — 100-Class Image Classification

## Introduction

This project implements a 100-class image classification pipeline for a
noisy-label competition dataset. The core idea is a two-stage approach:

1. **Baseline training** — train ResNet-152 with Squeeze-and-Excitation (SE)
   attention blocks for 10 epochs to generate reliable predicted probabilities
   over the full training set.
2. **Cleanlab label cleaning** — use those probabilities to automatically
   identify and remove mislabeled samples via Confident Learning
   (`find_label_issues`).
3. **Final training** — retrain on the cleaned, oversampled dataset for up to
   120 epochs using a two-phase LR schedule, Mixup/CutMix augmentation, and
   early stopping.

Key design choices:

| Component | Detail |
|-----------|--------|
| Backbone | ResNet-152, ImageNet-1K V2 weights |
| SE blocks | Channel attention after each residual stage (<1% param overhead) |
| Blur filtering | Discard images with Laplacian variance < 20 |
| Oversampling | Balance to 1,500 images per class |
| Augmentation | RandAugment + ColorJitter + Mixup + CutMix + RandomErasing |
| LR schedule | Frozen-head warmup → CosineAnnealingLR over full backbone |
| TTA | 10 stochastic passes averaged at test time |

---

## Environment Setup

**Requirements:** Python 3.9+, CUDA-capable GPU recommended.

```bash
# Clone the repository
git clone https://github.com/yefthajoshua/cv-hw1-resnet-cleanlab.git
cd cv-hw1-resnet-cleanlab

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install cleanlab scikit-learn opencv-python tqdm matplotlib
```

**Configure paths** — edit `src/config.py` and set:

```python
DATA_ROOT = pathlib.Path("/path/to/your/data")   # must contain train/, val/, test/
CHECKPOINT_PATH = pathlib.Path("checkpoints/best_cleanlab.pt")
```

---

## Usage

### 1. Explore the dataset (optional)

```bash
python explore_data.py
```

Produces `class_distribution.png`, `resolution_distribution.png`, and
`blur_distribution.png`.

### 2. Train — fresh run

```bash
python main01_training.py
```

Pipeline:
- Stage 1: 10-epoch baseline → `baseline_cleanlab.pt` + `keep_indices.npy`
- Cleanlab: removes ~172 mislabeled samples from 20,724
- Stage 2: up to 120 epochs on cleaned data → best checkpoint saved to
  `CHECKPOINT_PATH`

### 3. Train — resume from checkpoint

Set `RESUME = True` and update `RESUME_CKPT_PATH` / `RESUME_IDX_PATH` in
`src/config.py`, then:

```bash
python main01_training.py
```

### 4. Inference + t-SNE

```bash
# Run both
python main02_inference.py

# Inference only  →  test_predictions.csv
python main02_inference.py --mode inference

# t-SNE only  →  tsne_cloud.png
python main02_inference.py --mode tsne
```

---

## Performance Snapshot

| Stage | Val Accuracy |
|-------|-------------|
| Baseline (SE only, no Cleanlab, 10 epochs) | 77.67% |
| Final model (SE + Cleanlab, epoch 63 best) | **89.33%** |
| Improvement from Cleanlab cleaning | +11.66 pp |

Training details:
- GPU: Tesla T4 (Kaggle)
- Best checkpoint: epoch 63 / 75 (early stopping, patience = 25)
- Mixup/CutMix disabled after epoch 100 to sharpen class boundaries
- TTA (10 passes) used at inference

t-SNE of 2048-d validation embeddings shows tight, well-separated clusters
for most of the 100 classes, confirming strong discriminative representations.

![t-SNE](tsne_cloud.png)

---

## Project Structure

```
.
├── src/
│   ├── config.py        # Paths and hyperparameters
│   ├── transforms.py    # Train / val / TTA / embed transform pipelines
│   ├── datamodule.py    # Dataset classes and DataLoader utilities
│   ├── model.py         # ResNet-152 + SE blocks + custom head
│   ├── trainer.py       # train_epoch, validate, predict_probs, mixup, cutmix
│   └── utils.py         # EDA helpers
├── main01_training.py   # Baseline + Cleanlab + final training
├── main02_inference.py  # TTA inference + t-SNE visualisation
├── explore_data.py      # Dataset EDA script
└── README.md
```

## References

1. He et al., "Deep Residual Learning for Image Recognition", CVPR 2016.
   https://arxiv.org/abs/1512.03385
2. Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018.
   https://arxiv.org/abs/1709.01507
3. Northcutt et al., "Confident Learning: Estimating Uncertainty in Dataset
   Labels", JAIR 2021. https://arxiv.org/abs/1911.00068
4. Cleanlab GitHub. https://github.com/cleanlab/cleanlab
