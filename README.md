# Arabic-Indic Handwritten Number Recognition (`٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩`)

A simple, self-contained Jupyter notebook project following the 4 phases of the assignment: OpenCV preprocessing and segmentation, a **Custom CNN** trained from scratch, a **Transfer Learning ResNet18**, fair model comparison, and an interactive upload demo.

Everything lives in **`arabic_indic_recognition.ipynb`** (`14` short code cells, ~`400` lines total) and runs top to bottom with **Restart & Run All**.

## Project Structure

```text
Arabic-Indic-Recognition/
├── arabic_indic_recognition.ipynb                      # Standalone notebook (Phases 1–4)
├── Arabic_Indic_Number_Recognition_Project_Final.html  # Assignment brief
├── data/
│   ├── train-*.parquet & test-*.parquet                # MADBase dataset (59,999 train / 9,999 official test)
│   ├── my-images-preprocessed/0..9/                    # 330 own handwritten samples
│   └── real_numbers/                                   # Optional folder for real multi-digit photos
├── models/
│   ├── custom_cnn.pt                                   # Saved CustomCNN (0.41 MB)
│   └── transfer_resnet18.pt                            # Saved ResNet18 (42.73 MB)
├── reports/
│   ├── comparison_report.md
│   ├── training_curves.png
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   └── demo_sample.png
├── README.md
└── requirements.txt
```

## Setup & How to Run

1. Install the required libraries (plus Jupyter):
   ```bash
   pip install -r requirements.txt
   pip install jupyter
   ```
   *(For GPU training, install the CUDA build of PyTorch matching your NVIDIA driver.)*
2. Open `arabic_indic_recognition.ipynb` in Jupyter / VS Code / Google Colab and run **Kernel → Restart & Run All**.
   - Or run from a terminal:
     ```bash
     python -m jupyter nbconvert --to notebook --execute --inplace arabic_indic_recognition.ipynb
     ```

## Results (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`, `seed=42`)

| Metric | Custom CNN | ResNet18 (Transfer) |
| --- | ---: | ---: |
| Unseen Test Accuracy (`10,099` digits) | 99.06% | **99.17%** |
| MADBase Test Accuracy (`9,999`) | 99.08% | **99.17%** |
| Our Handwriting Test Accuracy (`100`) | 97.00% | **99.00%** |
| Unseen Test Loss (Cross-Entropy) | **0.0310** | 0.0338 |
| Complete Numbers: Clean (`30`) | 63.3% | **76.7%** |
| Complete Numbers: Tilted (`30`) | **66.7%** | 60.0% |
| Complete Numbers: Noisy (`30`) | 50.0% | **63.3%** |
| Complete Numbers: Overall (`90`) | 60.0% | **66.7%** |
| Training Time (s) | **23.4** (`10` epochs) | 81.4 (`5` epochs) |
| Parameters | **104,650** | 11,181,642 |
| Saved Model Size (MB) | **0.41** | 42.73 |
| Inference 1 Digit on CUDA (ms) | **0.48** | 2.47 |
| Inference 8 Digits on CUDA (ms) | **0.45** | 2.29 |
| Inference 8 Digits on CPU (ms) | **0.97** | 11.91 |

Full report and charts are in [`reports/comparison_report.md`](reports/comparison_report.md).
