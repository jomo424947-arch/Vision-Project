# Model Comparison Report: Custom CNN vs ResNet18

- **Dataset:** MADBase (`59,999` train / `9,999` test) + `330` own handwritten digits (`54,999` training samples after `×5` custom oversampling, `6,030` validation, `10,099` unseen test).
- **Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU`. Both models used the exact same splits, preprocessing, segmentation, and unseen test data.

## Model Architectures & Layer Details

### 1. Custom CNN (Built from Scratch)
- **Total layers:** `4` learnable weight layers (`3 Conv2d + 1 Linear`), plus `3 BatchNorm2d`, `3 ReLU`, `3 MaxPool2d`, `Flatten`, `Dropout(0.3)` (`15` layers total).
- **Total parameters:** `104,650` | **Training:** `Adam (lr=1e-3)`, `CrossEntropyLoss`, `10` epochs, batch `256`.

| Stage | Layers | Output Shape | Parameters |
| --- | --- | --- | ---: |
| Input | `28×28` grayscale, normalized to `[-1, 1]` | `1 × 28 × 28` | 0 |
| Block 1 | `Conv2d(1→32, 3×3, pad=1)` + `BatchNorm2d(32)` + `ReLU` + `MaxPool2d(2)` | `32 × 14 × 14` | 384 |
| Block 2 | `Conv2d(32→64, 3×3, pad=1)` + `BatchNorm2d(64)` + `ReLU` + `MaxPool2d(2)` | `64 × 7 × 7` | 18,624 |
| Block 3 | `Conv2d(64→128, 3×3, pad=1)` + `BatchNorm2d(128)` + `ReLU` + `MaxPool2d(2)` | `128 × 3 × 3` | 74,112 |
| Classifier | `Flatten` (`1,152`) + `Dropout(0.3)` + `Linear(1152→10)` | `10` | 11,530 |
| **Total** | | | **104,650** |

### 2. Transfer Learning — ResNet18 (Pretrained on ImageNet)
- **Total layers:** `18` main weight layers (`17` main `Conv2d` + `1` replaced `Linear` head, plus `3` `1×1` downsample `Conv2d` skip layers → `20 Conv2d`, `20 BatchNorm2d`, `1 Linear`).
- **Total parameters:** `11,181,642` | **Training:** ImageNet weights fine-tuned with `Adam (lr=1e-4)`, `CrossEntropyLoss`, `5` epochs, batch `256`.

| Stage | Layers | Output Shape | Parameters |
| --- | --- | --- | ---: |
| Input | Resize `28×28×1` → `64×64×3` RGB + ImageNet normalization | `3 × 64 × 64` | 0 |
| Stem | `Conv2d(3→64, 7×7, s=2)` + `BN` + `ReLU` + `MaxPool(3×3, s=2)` | `64 × 16 × 16` | 9,536 |
| `layer1` | 2 Residual BasicBlocks (`64` channels) | `64 × 16 × 16` | 147,968 |
| `layer2` | 2 Residual BasicBlocks (`128` channels, stride `2` + `1×1` skip) | `128 × 8 × 8` | 525,568 |
| `layer3` | 2 Residual BasicBlocks (`256` channels, stride `2` + `1×1` skip) | `256 × 4 × 4` | 2,099,712 |
| `layer4` | 2 Residual BasicBlocks (`512` channels, stride `2` + `1×1` skip) | `512 × 2 × 2` | 8,393,728 |
| Classifier | `AdaptiveAvgPool2d(1×1)` + replaced `Linear(512→10)` | `10` | 5,130 |
| **Total** | | | **11,181,642** |

## Comparison Table
| Metric | Custom CNN | ResNet18 (Transfer) |
| --- | ---: | ---: |
| Unseen Test Accuracy (10,099 digits) | 99.06% | 99.17% |
| MADBase Test Accuracy (9,999) | 99.08% | 99.17% |
| Our Handwriting Test Accuracy (100) | 97.00% | 99.00% |
| Unseen Test Loss (Cross-Entropy) | 0.0310 | 0.0338 |
| Complete Numbers: Clean (30) | 63.3% | 76.7% |
| Complete Numbers: Tilted (30) | 66.7% | 60.0% |
| Complete Numbers: Noisy (30) | 50.0% | 63.3% |
| Complete Numbers: Overall (90) | 60.0% | 66.7% |
| Training Time (s) | 23.4 | 81.4 |
| Parameters | 104,650 | 11,181,642 |
| Saved Model Size (MB) | 0.41 | 42.73 |
| Inference 1 Digit on CUDA (ms) | 0.48 | 2.47 |
| Inference 8 Digits on CUDA (ms) | 0.45 | 2.29 |
| Inference 8 Digits on CPU (ms) | 0.97 | 11.91 |

## Conclusion
- On isolated unseen digits (`10,099`), both models match closely (**99.06%** vs **99.17%**).
- On complete multi-digit numbers (`90` unseen numbers across clean, tilted, and noisy), **ResNet18** scored higher (**66.7%** vs **60.0%**), showing stronger tolerance to tilt and noise.
- On efficiency, **Custom CNN** is **105x smaller** (`0.41 MB` vs `42.73 MB`), trains faster (`23.4 s` vs `81.4 s`), and runs **12.2x faster on CPU**.
- **Limitation:** Simple contour segmentation does not separate touching digits.
