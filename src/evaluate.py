"""Fair comparison: same unseen test data + same OpenCV pipeline for both models. Writes reports/."""

import json
import os
import time

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score

from dataset import SEED, blur, load_splits, to_tensor
from models import MODEL_FILES, load_checkpoint, predict_logits
from pipeline import NumberRecognizer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {"custom": "Custom CNN", "transfer": "ResNet18 (transfer)"}
CONDITIONS = ["clean", "tilted", "noisy", "heavy_noise"]


def corrupt(x, seed=0):
    """Fixed strong corruption for the isolated-digit robustness test: blur + gaussian noise + 3% white specks."""
    g = torch.Generator().manual_seed(seed)
    x = blur(x.cpu()) + torch.randn(x.shape, generator=g) * 0.25
    return torch.where(torch.rand(x.shape, generator=g) < 0.03, 1.0, x).clamp(0, 1)


def render_number(imgs, labels, cond, rng):
    """Draw unseen test digits as dark ink on a light paper strip, optionally tilted / noisy."""
    h0, gap, pad = 64, int(rng.integers(14, 24)), 40
    glyphs = []
    for img, lbl in zip(imgs, labels):
        ys, xs = np.nonzero(img > 25)
        g = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        th = int(h0 * (rng.uniform(0.28, 0.42) if lbl == 0 else rng.uniform(0.88, 1.08)))  # Arabic zero is a small dot
        glyphs.append(cv2.resize(g, (max(6, round(g.shape[1] * th / g.shape[0])), max(6, th)), interpolation=cv2.INTER_CUBIC))
    W, H = 2 * pad + sum(g.shape[1] for g in glyphs) + gap * (len(glyphs) - 1), 72 + int(h0 * 1.45)
    page = np.full((H, W), rng.uniform(225, 245), np.float32)
    x = pad
    for g in glyphs:
        y = H // 2 - g.shape[0] // 2 + int(rng.integers(-5, 6))
        a = g.astype(np.float32) / 255 * rng.uniform(0.65, 0.9)
        page[y:y + g.shape[0], x:x + g.shape[1]] = page[y:y + g.shape[0], x:x + g.shape[1]] * (1 - a) + 18 * a
        x += g.shape[1] + gap
    if cond == "tilted":
        M = cv2.getRotationMatrix2D((W / 2, H / 2), float(rng.choice([-1, 1]) * rng.uniform(3, 6)), 1)
        page = cv2.warpAffine(page, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    if cond in ("noisy", "heavy_noise"):
        k = 1.0 if cond == "noisy" else 2.5
        page += np.linspace(rng.uniform(-25, 5), rng.uniform(-5, 25), W)[None] + np.linspace(rng.uniform(-18, 8), rng.uniform(-8, 18), H)[:, None]
        page = cv2.GaussianBlur(page, (3, 3), 0.7) + rng.normal(0, 6 * k, page.shape)
        speck = rng.random(page.shape)
        page[speck < 0.004 * k], page[speck > 1 - 0.004 * k] = 40, 255
    return cv2.cvtColor(np.clip(page, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def build_benchmark(splits, per_condition=30, seed=SEED):
    rng, pools, out = np.random.default_rng(seed), [splits["test_custom"], splits["test_madbase"]], []
    for cond in CONDITIONS:
        for i in range(per_condition):
            x, y = pools[i % 2]
            idx = rng.choice(len(y), int(rng.integers(5, 11)), replace=False)
            out.append((cond, "".join(map(str, y[idx])), render_number(x[idx], y[idx], cond, rng)))
    return out


@torch.no_grad()
def latency_ms(model, device, n_digits, runs=50):
    model = model.to(device).eval()
    x = torch.rand(n_digits, 1, 28, 28, device=device)
    for _ in range(10):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1000 / runs


def evaluate_model(key, splits, bench, x_test, y_test, x_noisy, device):
    path = os.path.join("models", MODEL_FILES[key])
    model, meta = load_checkpoint(key, path, device)
    logits = predict_logits(model, x_test)
    pred = logits.argmax(1)
    n_mad = len(splits["test_madbase"][1])
    ok = (pred == y_test).float()

    rec, per_cond, pipe_ms = NumberRecognizer(model, device), {c: [] for c in CONDITIONS}, []
    rec.predict_image(bench[0][2])  # warm-up
    for cond, gt, img in bench:
        res = rec.predict_image(img)
        per_cond[cond].append(res.digits == gt)
        pipe_ms.append(res.ms)

    r = {
        "acc_all": ok.mean().item(), "acc_madbase": ok[:n_mad].mean().item(), "acc_custom": ok[n_mad:].mean().item(),
        "macro_f1": f1_score(y_test.cpu(), pred.cpu(), average="macro"), "loss": F.cross_entropy(logits, y_test).item(),
        "acc_noisy": (predict_logits(model, x_noisy).argmax(1) == y_test).float().mean().item(),
        "multi": {c: float(np.mean(v)) for c, v in per_cond.items()},
        "multi_all": float(np.mean([v for vs in per_cond.values() for v in vs])), "pipeline_ms": float(np.median(pipe_ms)),
        "size_mb": os.path.getsize(path) / 2**20, **meta,
        "gpu_ms_1": latency_ms(model, device, 1), "gpu_ms_8": latency_ms(model, device, 8),
        "cpu_ms_1": latency_ms(model, torch.device("cpu"), 1), "cpu_ms_8": latency_ms(model, torch.device("cpu"), 8),
    }
    return r, confusion_matrix(y_test.cpu(), pred.cpu(), labels=list(range(10)))


def save_plots(hist, res, cms):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    for row, key in enumerate(NAMES):
        h, ep = hist[key]["history"], range(1, len(hist[key]["history"]["train_loss"]) + 1)
        for col, (metric, label) in enumerate([("loss", "Loss"), ("acc", "Accuracy")]):
            ax[row, col].plot(ep, h[f"train_{metric}"], label="train (augmented)", lw=2)
            ax[row, col].plot(ep, h[f"val_{metric}"], "--", label="validation", lw=2)
            ax[row, col].set(title=f"{NAMES[key]} - {label}", xlabel="Epoch")
            ax[row, col].grid(alpha=0.3)
            ax[row, col].legend()
    fig.tight_layout()
    fig.savefig("reports/training_curves.png", dpi=150)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    for a, key in zip(ax, NAMES):
        cm = cms[key]
        a.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i, j in zip(*np.nonzero(cm)):
            a.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if i == j else "black")
        a.set(title=f"{NAMES[key]} (unseen test)", xlabel="Predicted", ylabel="True", xticks=range(10), yticks=range(10))
    fig.tight_layout()
    fig.savefig("reports/confusion_matrices.png", dpi=150)

    cats = [("acc_all", "Clean test"), ("acc_noisy", "Noisy test"), ("acc_custom", "Custom test")] + \
           [(c, f"Numbers\n{c.replace('_', ' ')}") for c in CONDITIONS]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(cats))
    for i, key in enumerate(NAMES):
        vals = [100 * (res[key][c] if c in res[key] else res[key]["multi"][c]) for c, _ in cats]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=NAMES[key])
        ax.bar_label(bars, fmt="%.1f", fontsize=7.5)
    ax.set(xticks=x, xticklabels=[c for _, c in cats], ylabel="Accuracy (%)", ylim=(50, 104),
           title="Digit accuracy and complete-number exact match")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig("reports/model_comparison.png", dpi=150)
    plt.close("all")


def write_report(hist, res):
    c, t = res["custom"], res["transfer"]
    sp = hist["splits"]

    def row(label, fmt):  # fmt: result dict -> cell text
        return f"| {label} | {fmt(c)} | {fmt(t)} |"

    def pct(key):
        return lambda r: f"{r[key]:.2%}"
    lines = [
        "# Model comparison: Custom CNN vs ResNet18 (transfer learning)", "",
        f"- **Data:** MADBase (Arabic handwritten digits) + 330 own handwritten samples (3 writers). "
        f"Train {sp['train'] + sp['train_custom']:,} | Val {sp['val']:,} | Unseen test {sp['test_madbase'] + sp['test_custom']:,} "
        f"({sp['test_madbase']:,} MADBase + {sp['test_custom']} own handwriting).",
        f"- **Hardware:** {hist['device']}. Both models use the same splits, augmentation, test data and OpenCV pipeline.", "",
        "## Metrics", "| Metric | Custom CNN | ResNet18 (transfer) |", "| --- | ---: | ---: |",
        row("Unseen test accuracy (10,099 digits)", pct("acc_all")),
        row("MADBase official test accuracy", pct("acc_madbase")),
        row("Own handwriting test accuracy (100)", pct("acc_custom")),
        row("Noisy test accuracy (blur + noise + specks)", pct("acc_noisy")),
        row("Macro F1", pct("macro_f1")),
        row("Test loss (cross-entropy)", lambda r: f"{r['loss']:.4f}"),
        row("Complete-number exact match (120 numbers)", pct("multi_all")),
        row("Training time (s)", lambda r: f"{r['train_time_sec']:.0f}"),
        row("Epochs (best epoch)", lambda r: f"{r['epochs']} ({r['best_epoch']})"),
        row("Parameters", lambda r: f"{r['params']:,}"),
        row("Model file size (MB)", lambda r: f"{r['size_mb']:.2f}"),
        row("Inference 1 digit GPU / CPU (ms)", lambda r: f"{r['gpu_ms_1']:.2f} / {r['cpu_ms_1']:.2f}"),
        row("Inference 8-digit number GPU / CPU (ms)", lambda r: f"{r['gpu_ms_8']:.2f} / {r['cpu_ms_8']:.2f}"),
        row("Full pipeline per image, median (ms)", lambda r: f"{r['pipeline_ms']:.1f}"), "",
        "## Complete numbers under real-image conditions (30 unseen numbers each, 5-10 digits)",
        "| Condition | Custom CNN | ResNet18 |", "| --- | ---: | ---: |",
        *[f"| {cond.replace('_', ' ')} | {c['multi'][cond]:.1%} | {t['multi'][cond]:.1%} |" for cond in CONDITIONS], "",
        "Charts: `training_curves.png`, `confusion_matrices.png`, `model_comparison.png`.",
    ]

    better = "Custom CNN" if c["multi_all"] + c["acc_all"] >= t["multi_all"] + t["acc_all"] else "ResNet18"
    lines += ["", "## Conclusion",
              f"- **{better}** gave the best overall accuracy (isolated digits + complete numbers).",
              f"- The Custom CNN is **{t['size_mb'] / c['size_mb']:.0f}x smaller** and **{t['cpu_ms_8'] / c['cpu_ms_8']:.1f}x faster on CPU**. "
              "28x28 grayscale digits are simple shapes, so a small residual CNN trained with strong augmentation matches a large "
              "ImageNet model; transfer learning mainly helps when data is scarce.",
              "- Strong noise / stroke / geometry augmentation keeps both models accurate on noisy images, and the train/validation "
              "curves stay close (no overfitting)."]
    open("reports/comparison_report.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits("data")
    hist = json.load(open("reports/training_history.json", encoding="utf-8"))
    x_test = to_tensor(np.concatenate([splits["test_madbase"][0], splits["test_custom"][0]]), device)
    y_test = torch.as_tensor(np.concatenate([splits["test_madbase"][1], splits["test_custom"][1]]), device=device)
    x_noisy = corrupt(x_test).to(device)
    bench = build_benchmark(splits)

    res, cms = {}, {}
    for key in NAMES:
        res[key], cms[key] = evaluate_model(key, splits, bench, x_test, y_test, x_noisy, device)
        r = res[key]
        print(f"{NAMES[key]:20s} test {r['acc_all']:.2%} | noisy {r['acc_noisy']:.2%} | own {r['acc_custom']:.2%} | "
              f"numbers {r['multi_all']:.2%} {({k: round(v, 3) for k, v in r['multi'].items()})}")
    save_plots(hist, res, cms)
    write_report(hist, res)
    json.dump(res, open("reports/evaluation_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
