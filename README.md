# UMT-CAM

**Uncertainty-Guided Multi-Scale Three-Path Class Activation Mapping for Weakly Supervised Object Localization and Brain Tumor Diagnosis**

Official implementation of UMT-CAM — a post-hoc class activation mapping framework for weakly supervised object localization (WSOL) and segmentation (WSSS), trained with **image-level labels only**.

## Overview

UMT-CAM integrates three modules:

- **Three-Path Activation Decomposition** — decomposes the classification response into a Gain Map (positive evidence), a Difference Map (class-discriminative features), and an Inhibition Map (background interference).
- **Triple Uncertainty-Guided Fusion** — adaptively weights the three components by component reliability, spatial consistency, and global classification confidence, within a single forward–backward pass.
- **Region-Aware Multi-Scale Aggregation** — fuses deep semantic cues with shallow geometric details via cross-layer consistency and edge-aware enhancement.

## Environment

Developed with Python 3.10 and PyTorch 2.5.1 on a single NVIDIA RTX 4060 (8 GB).

```bash
git clone https://github.com/2025-SZ/UMT-CAM.git
cd UMT-CAM

conda create -n umtcam python=3.10 -y
conda activate umtcam

# Install PyTorch 2.5.1 matching your CUDA version (see https://pytorch.org)
pip install torch==2.5.1 torchvision
pip install -r requirements.txt
```

`requirements.txt`:

```
numpy
scipy
opencv-python
scikit-image
Pillow
matplotlib
tqdm
nibabel        # for reading BraTS 2021 NIfTI volumes
```

## Datasets

| Dataset | Task | Download |
|---|---|---|
| CUB-200-2011 | Fine-grained WSOL | https://www.vision.caltech.edu/datasets/cub_200_2011/ |
| Stanford Cars | Fine-grained WSOL | https://opendatalab.org.cn/OpenDataLab/Stanford_Cars |
| Kaggle Brain Tumor (with bounding boxes) | Weakly supervised localization | https://www.kaggle.com/datasets/ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes |
| BraTS 2021 | Weakly supervised segmentation | https://www.med.upenn.edu/cbica/brats2021/ |

Preparation notes:

- **CUB-200-2011 / Stanford Cars:** official train/test split; trained with image-level labels only.
- **Kaggle Brain Tumor:** 4 classes (Glioma, Meningioma, Pituitary Tumor, No Tumor), official split; ground-truth boxes are used for evaluation only.
- **BraTS 2021:** FLAIR modality, axial slices; slices with tumor area below 0.5% are filtered out; only binary image-level labels (tumor present/absent) are used during training.

## Training

UMT-CAM is built on an ImageNet-pretrained backbone (ResNet-50 by default; VGG-16 also supported). Common configuration:

- Optimizer: SGD, momentum 0.9, weight decay 1e-4
- Learning rate: 0.01 with cosine annealing to 1e-5
- Epochs: 100
- Batch size: 16 (224×224 inputs) / 4 (512×512 inputs)
- Normalization: ImageNet mean/std
- Input: natural images resized to 256×256 and randomly cropped to 224×224 with random horizontal flip; Kaggle Brain Tumor kept at 512×512; BraTS 2021 FLAIR slices resized and center-cropped to 224×224

UMT-CAM adopts a dual-branch design and a two-stage training scheme:

1. **Stage 1** — train the full network (backbone + classification branch) for image-level classification.
2. **Stage 2** — freeze the backbone and the classification branch, and fine-tune only the CAM-generation branch so that it learns activation-aligned weights on top of the fixed representations.

During inference, classification uses the first branch and CAM generation uses the second branch. All modules run on already-extracted features through deterministic tensor operations, so repeated inference yields consistent results.


