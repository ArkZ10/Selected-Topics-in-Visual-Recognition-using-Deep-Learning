# Noisy-Label Image Classification

## Introduction

This project tackles 100-class image classification on a dataset with noisy
(partially mislabeled) training labels, predicting a single class per image
and reporting top-1 accuracy on a held-out validation split.

**ResNet-152 + SE (baseline) → ResNet-152 + SE + Cleanlab-cleaned data (final)**

The final model is a ResNet-152 backbone (He et al., "Deep Residual Learning
for Image Recognition," CVPR 2016, https://arxiv.org/abs/1512.03385)
pretrained on ImageNet-1K, augmented with Squeeze-and-Excitation channel
attention blocks (Hu et al., "Squeeze-and-Excitation Networks," CVPR 2018,
https://arxiv.org/abs/1709.01507) after every residual stage and a deeper
BatchNorm-ReLU-Dropout classifier head.

| Model | Val Accuracy |
|-------|-------------|
| ResNet-152 + SE (baseline) | 77.67% |
| **ResNet-152 + SE + Cleanlab (final)** | **89.33%** |

---

## Environment Setup

```bash
git clone https://github.com/ArkZ10/cleanlab-noisy-classification.git
cd cleanlab-noisy-classification

python -m venv .venv
source .venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

---

## Usage

### 1. Prepare the dataset

Arrange images in an `ImageFolder` layout, then point `DATA_ROOT` in
[`src/config.py`](src/config.py) at the root:

```bash
data/
├── train/
│   ├── 0/              # one folder per class, 0-99
│   │   ├── img0001.jpg
│   │   └── ...
│   ├── 1/
│   └── ...
├── val/
│   ├── 0/
│   ├── 1/
│   └── ...
└── test/                # flat, unlabelled
    ├── img0001.jpg
    └── ...
```

### 2. Explore / preprocess the dataset

```bash
python explore_data.py
```

Produces `class_distribution.png`, `resolution_distribution.png`, and
`blur_distribution.png`.

### 3. Train

```bash
python main01_training.py
```

Runs baseline training → Cleanlab label filtering (`find_label_issues`) →
final training; the best checkpoint is saved to `CHECKPOINT_PATH`
(`src/config.py`).

### 4. Run inference

```bash
python main02_inference.py --mode inference
```

Writes `test_predictions.csv`, averaged over `N_TTA` stochastic passes plus
one deterministic pass.

### 5. Evaluate

```bash
python main02_inference.py --mode tsne
```

Extracts 2048-d validation embeddings and saves `tsne_cloud.png` for
qualitative cluster separation; validation accuracy itself is printed each
epoch during training (step 3).

---

## Performance Snapshot

| Model | Backbone | Key Addition | Val Accuracy | Test Accuracy |
|-------|----------|---------------|-------------|---------------|
| Baseline | ResNet-152 (ImageNet-1K V2) | SE attention blocks | 77.67% | – |
| **Final** | **ResNet-152 (ImageNet-1K V2)** | **Cleanlab-cleaned + oversampled data, Mixup/CutMix, two-phase LR, TTA** | **89.33%** | **–** |

*Test set has no local ground-truth labels; predictions are written to
`test_predictions.csv`.*

![t-SNE](tsne_cloud.png)
