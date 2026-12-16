# Arabic-Indic Handwritten Number Recognition (`٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩`)

End-to-end computer vision system for reading multi-digit handwritten Arabic-Indic numbers (phone numbers, student IDs, etc.) using OpenCV segmentation and comparing a **Custom CNN** (from scratch) against a **Transfer Learning model (ResNet18)**.

## Project Structure

```text
Arabic-Indic-Recognition/
├── data/
│   ├── train-*.parquet & test-*.parquet   # MADBase (AHDBase) dataset (69,998 images)
│   ├── my-images-preprocessed/0..9/       # Additional preprocessed handwritten samples (330 images)
│   └── preprocess_digits.py               # Page photo -> 28x28 white-on-black preprocessing
├── src/
│   ├── dataset.py                         # Dataset merging, stratified splits, augmentation
│   ├── pipeline.py                        # OpenCV preprocessing, segmentation & recognition pipeline
│   ├── models.py                          # CustomCNN & Transfer Learning ResNet18
│   ├── train.py                           # GPU training with AMP, CosineAnnealing & early stopping
│   └── evaluate.py                        # Fair evaluation across all 6 metrics + charts & report
├── models/
│   ├── custom_cnn.pt                      # Trained Residual Custom CNN (2.33 MB)
│   └── transfer_resnet18.pt               # Trained ResNet18 checkpoint (42.73 MB)
├── reports/
│   ├── comparison_report.md               # Full model comparison report
│   ├── training_curves.png
│   ├── confusion_matrices.png
│   └── model_comparison.png
├── app/
│   └── app.py                             # Streamlit web app (upload + camera + model comparison)
└── requirements.txt
```

## Dataset & Splits

- **Base Dataset:** MADBase / AHDBase Arabic Handwritten Digits (`59,999` train + `9,999` official test, `28×28` grayscale, white ink on black background).
- **Custom Handwritten Samples:** `330` preprocessed real pen-on-paper digits (`33` per class across `3` writers) in `data/my-images-preprocessed/`, processed with `data/preprocess_digits.py`.
- **Zero-Leakage Stratified Splits (`seed=42`):**
  - **Train:** `54,199` (`53,999` MADBase + `200` Custom)
  - **Validation:** `6,030` (`6,000` MADBase + `30` Custom)
  - **Unseen Test:** `10,099` (`9,999` Official MADBase Test + `100` Unseen Custom Test)

## Setup

```bash
pip install -r requirements.txt
```

*(For GPU training, install the CUDA build of PyTorch matching your NVIDIA driver.)*

## Reproduce Experiments

1. **Train both models on GPU (or CPU):**
   ```bash
   python src/train.py --model both
   ```
   *(Use `--model custom` or `--model transfer` to train a single model.)*

2. **Evaluate both models fairly and regenerate charts & report:**
   ```bash
   python src/evaluate.py
   ```
   *(Optional: place real photographed multi-digit number images in `data/real_numbers/` named by their ground-truth digits, e.g. `0102593847.jpg`, and `evaluate.py` will score them automatically.)*

3. **Run the web application (Streamlit):**
   ```bash
   streamlit run app/app.py
   ```
   Upload an image or capture from camera, view the preprocessed binary mask and detected `28×28` digit crops, and switch between **Custom CNN**, **ResNet18**, or **Compare Both**.

4. **Run inference on any multi-digit image from Python:**
   ```python
   import cv2, sys, torch
   sys.path.insert(0, "src")
   from models import load_checkpoint
   from pipeline import NumberRecognizer

   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   model, _ = load_checkpoint("custom", "models/custom_cnn.pt", device)
   result = NumberRecognizer(model, device).predict_image(cv2.imread("path/to/number.jpg"))
   print(result.arabic, "->", result.digits)
   ```

## Summary Results (Unseen Test Data)

| Metric | Custom CNN (Residual) | Transfer Learning (ResNet18) |
| --- | ---: | ---: |
| Combined Unseen Test Accuracy (`10,099`) | 99.44% | **99.45%** |
| Noisy Unseen Test Accuracy (blur + noise + specks) | **98.78%** | 98.48% |
| Custom Handwritten Unseen Test (`100`) | **99.00%** | **99.00%** |
| Multi-Digit Exact Match (`120` numbers, incl. heavy noise) | **90.83%** | 89.17% |
| Heavy-Noise Multi-Digit Exact Match (`30` numbers) | **93.3%** | 86.7% |
| Saved Model Size | **2.33 MB** (`603K` params) | 42.73 MB (`11.2M` params) |
| Inference (8-Digit Number, GPU / CPU) | **2.25 ms / 7.16 ms** | 3.55 ms / 33.36 ms |

Full details and charts are available in [`reports/comparison_report.md`](reports/comparison_report.md).
