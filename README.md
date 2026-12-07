# A Task-Dependent Comparison of U-Net, DeepLabv3 and BiSeNet for Semantic Segmentation, Drivable Area Detection and Lane Detection for Autonomous Driving

Official PyTorch implementation for the paper:  
**"A Task-Dependent Comparison of U-Net, DeepLabv3 and BiSeNet for Semantic Segmentation, Drivable Area Detection and Lane Detection for Autonomous Driving"**  
*Faidra Bogianoglou Vrachnou, Iraklis Spiliotis*  
Department of Electrical and Computer Engineering, Democritus University of Thrace, Greece

---

## Overview

This repository contains the training, evaluation, preprocessing, and benchmarking code comparing three representative convolutional segmentation architectures—**U-Net**, **DeepLabv3**, and a custom **Hybrid BiSeNet**—across three perception tasks of increasing geometric difficulty on the **BDD100K** dataset:

1. **19-Class Semantic Segmentation** (full scene parsing)
2. **3-Class Drivable Area Detection** (background, direct drivable area, alternative drivable area)
3. **Binary Lane Detection** (rasterized from vector `poly2d` annotations, trained with Dice loss)

A classical **Canny edge detection + Probabilistic Hough Transform** baseline is also included for qualitative comparison on lane detection.

---

## Key Quantitative Results (BDD100K Validation Set)

| Model | Semantic Seg. (19 cl.) mIoU (%) | Drivable Area (3 cl.) mIoU (%) | Lane Detection (2 cl.) Lane IoU (%) |
| :--- | :---: | :---: | :---: |
| **U-Net** | 42.89 | 87.92 | **62.53** |
| **DeepLabv3** | **43.17** | 88.46 | 60.76 |
| **BiSeNet (Hybrid)** | 39.47 | **90.24** | 58.19 |

### Computational Efficiency (NVIDIA RTX 3080, 352×640, FP32, Batch Size 1)

| Model | Backbone | Parameters (M) | GFLOPs | Inference Speed (FPS) |
| :--- | :--- | :---: | :---: | :---: |
| **U-Net** | ResNet-34 | 24.44 | 55.14 | 91.31 |
| **DeepLabv3** | ResNet-34 | 26.01 | 188.16 | 99.46 |
| **BiSeNet (Hybrid)** | ResNet-18 | 13.88 | 24.34 | 136.08 |

---

## Dataset

All experiments use the official splits of the **BDD100K 10K subset** (7,000 training / 1,000 validation / 2,000 test images).
* The dataset is publicly available from the [BDD100K website](https://bdd-data.berkeley.edu/).
* For lane detection, pixel-wise binary masks are generated from the dataset's JSON `poly2d` annotations using OpenCV (`cv2.polylines` with 8-pixel line thickness).

---

## Requirements

* Python 3.x
* PyTorch & TorchVision
* `segmentation-models-pytorch`
* `albumentations`
* `opencv-python`
* `thop` (for GFLOPs / parameter profiling)
