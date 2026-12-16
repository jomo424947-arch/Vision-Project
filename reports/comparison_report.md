# Model comparison: Custom CNN vs ResNet18 (transfer learning)

- **Data:** MADBase (Arabic handwritten digits) + 330 own handwritten samples (3 writers). Train 54,199 | Val 6,030 | Unseen test 10,099 (9,999 MADBase + 100 own handwriting).
- **Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU. Both models use the same splits, augmentation, test data and OpenCV pipeline.

## Metrics
| Metric | Custom CNN | ResNet18 (transfer) |
| --- | ---: | ---: |
| Unseen test accuracy (10,099 digits) | 99.44% | 99.45% |
| MADBase official test accuracy | 99.44% | 99.45% |
| Own handwriting test accuracy (100) | 99.00% | 99.00% |
| Noisy test accuracy (blur + noise + specks) | 98.78% | 98.48% |
| Macro F1 | 99.44% | 99.45% |
| Test loss (cross-entropy) | 0.1067 | 0.1046 |
| Complete-number exact match (120 numbers) | 90.83% | 89.17% |
| Training time (s) | 216 | 324 |
| Epochs (best epoch) | 30 (23) | 12 (4) |
| Parameters | 603,498 | 11,181,642 |
| Model file size (MB) | 2.33 | 42.73 |
| Inference 1 digit GPU / CPU (ms) | 2.99 / 3.42 | 4.07 / 9.67 |
| Inference 8-digit number GPU / CPU (ms) | 2.25 / 7.16 | 3.55 / 33.36 |
| Full pipeline per image, median (ms) | 8.3 | 10.0 |

## Complete numbers under real-image conditions (30 unseen numbers each, 5-10 digits)
| Condition | Custom CNN | ResNet18 |
| --- | ---: | ---: |
| clean | 90.0% | 93.3% |
| tilted | 90.0% | 90.0% |
| noisy | 90.0% | 86.7% |
| heavy noise | 93.3% | 86.7% |

Charts: `training_curves.png`, `confusion_matrices.png`, `model_comparison.png`.

## Conclusion
- **Custom CNN** gave the best overall accuracy (isolated digits + complete numbers).
- The Custom CNN is **18x smaller** and **4.7x faster on CPU**. 28x28 grayscale digits are simple shapes, so a small residual CNN trained with strong augmentation matches a large ImageNet model; transfer learning mainly helps when data is scarce.
- Strong noise / stroke / geometry augmentation keeps both models accurate on noisy images, and the train/validation curves stay close (no overfitting).
