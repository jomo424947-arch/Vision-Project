"""Data loading, zero-leakage splits and GPU batch augmentation (handwriting + noise)."""

import glob
import io
import os

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split

SEED = 42
_BLUR = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]).div(16).view(1, 1, 3, 3)


def _read_parquet(pattern):
    table = pq.read_table(sorted(glob.glob(pattern))[0])
    x = np.stack([np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("L")) for d in table["image"].to_pylist()])
    return x, table["label"].to_numpy().astype(np.int64)


def _read_custom(root):
    xs, ys, groups = [], [], []
    for cls in range(10):
        folder = os.path.join(root, str(cls))
        for name in sorted(os.listdir(folder)):
            img = cv2.imread(os.path.join(folder, name), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            parts = os.path.splitext(name)[0].split("_")
            xs.append(cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA))
            ys.append(cls)
            groups.append(f"{cls}_{parts[2] if len(parts) > 3 else 'writer_A'}")
    return np.array(xs, np.uint8), np.array(ys, np.int64), np.array(groups)


def load_splits(data_dir="data", seed=SEED):
    """MADBase train -> 90/10 train/val, official MADBase test kept unseen.
    Custom handwriting (330) -> 200 train / 30 val / 100 unseen test, stratified by class and writer."""
    mx, my = _read_parquet(os.path.join(data_dir, "train-*.parquet"))
    tx, ty = _read_parquet(os.path.join(data_dir, "test-*.parquet"))
    mx_tr, mx_va, my_tr, my_va = train_test_split(mx, my, test_size=0.1, stratify=my, random_state=seed)

    cx, cy, cg = _read_custom(os.path.join(data_dir, "my-images-preprocessed"))
    cx_dev, cx_te, cy_dev, cy_te, cg_dev, _ = train_test_split(cx, cy, cg, test_size=100, stratify=cg, random_state=seed)
    cx_tr, cx_va, cy_tr, cy_va = train_test_split(cx_dev, cy_dev, test_size=30, stratify=cg_dev, random_state=seed)

    return {
        "train": (mx_tr, my_tr),
        "train_custom": (cx_tr, cy_tr),
        "val": (np.concatenate([mx_va, cx_va]), np.concatenate([my_va, cy_va])),
        "test_madbase": (tx, ty),
        "test_custom": (cx_te, cy_te),
    }


def to_tensor(x, device="cpu"):
    """uint8 (N,28,28) -> float (N,1,28,28) in [0,1]."""
    return torch.as_tensor(x, device=device).float().div(255).unsqueeze(1)


def blur(x):
    return F.conv2d(x, _BLUR.to(x.device), padding=1)


def augment(x):
    """Random handwriting variation + image degradation on a GPU batch (B,1,28,28) in [0,1]."""
    b, dev = x.size(0), x.device

    def rand(*shape):
        return torch.rand(*shape, device=dev)

    def sym(n):  # uniform in [-1, 1]
        return rand(n) * 2 - 1

    # 1) stroke thickness: thin thick strokes (erode) or thicken thin ones (dilate)
    p = rand(b, 1, 1, 1)
    padded = F.pad(x, (0, 1, 0, 1))
    thick = x.mean((1, 2, 3), keepdim=True) > 0.06
    x = torch.where((p < 0.25) & thick, -F.max_pool2d(-padded, 2, 1),
                    torch.where(p > 0.75, F.max_pool2d(padded, 2, 1), x))

    # 2) affine (+-17 deg, +-15% scale, shear, +-2 px shift) + mild elastic warp
    a, s, sh = sym(b) * 0.30, 1 + sym(b) * 0.15, sym(b) * 0.15
    theta = torch.stack([torch.stack([a.cos() / s, (sh - a.sin()) / s, sym(b) * 0.14], 1),
                         torch.stack([a.sin() / s, a.cos() / s, sym(b) * 0.14], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    flow = F.interpolate(torch.randn(b, 2, 4, 4, device=dev) * 0.035, size=(28, 28), mode="bicubic", align_corners=False)
    x = F.grid_sample(x, grid + flow.permute(0, 2, 3, 1), align_corners=False)

    # 3) degradations: blur, gaussian noise, salt specks, pepper holes, broken stroke (cutout)
    x = torch.where(rand(b, 1, 1, 1) < 0.3, blur(x), x)
    x = x + torch.randn_like(x) * rand(b, 1, 1, 1) * 0.25 * (rand(b, 1, 1, 1) < 0.5)
    x = torch.where(rand(*x.shape) < 0.03 * (rand(b, 1, 1, 1) < 0.3), torch.ones_like(x), x)
    x = torch.where(rand(*x.shape) < 0.08 * (rand(b, 1, 1, 1) < 0.3), torch.zeros_like(x), x)
    yy, xx = torch.meshgrid(torch.arange(28, device=dev), torch.arange(28, device=dev), indexing="ij")
    cx, cy, r = rand(b, 1, 1) * 28, rand(b, 1, 1) * 28, 1.5 + rand(b, 1, 1) * 2
    hole = ((xx - cx).abs() < r) & ((yy - cy).abs() < r) & (rand(b, 1, 1) < 0.25)
    return x.masked_fill(hole.unsqueeze(1), 0).clamp(0, 1)
