"""OpenCV preprocessing -> digit segmentation -> 28x28 crops -> model -> full number (shared by both models)."""

import itertools
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"


def to_arabic(digits):
    return "".join(ARABIC_DIGITS[int(d)] for d in digits)


@dataclass
class Result:
    digits: str
    arabic: str
    confidences: list
    boxes: list
    crops: list
    binary: np.ndarray
    annotated: np.ndarray
    ms: float


def preprocess(bgr, max_side=1200):
    """Return (resized BGR, ink map, binary mask). Removes shadows / uneven light and paper texture."""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    scale = max_side / max(bgr.shape[:2])
    if scale < 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Only denoise when background actually has pixel grain/specks; keep clean tiny '٠' dots untouched
    noisy = float(np.median(np.abs(cv2.Laplacian(gray, cv2.CV_32F)))) > 6.0
    if noisy and min(gray.shape) >= 48:
        gray = cv2.medianBlur(gray, 3)

    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if np.median(border) >= 127:  # dark ink on light paper -> subtract the estimated background
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        k = int(np.clip(0.22 * min(small.shape), 13, 61)) | 1
        bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        ink = cv2.subtract(cv2.resize(bg, gray.shape[::-1]), gray).astype(np.float32)
    else:  # already light ink on dark background
        ink = gray.astype(np.float32)

    ink = np.clip(ink - np.percentile(ink, 70), 0, None)
    hi = np.percentile(ink, 99.5)
    if hi < 8:
        empty = np.zeros_like(gray)
        return bgr, empty, empty
    ink = np.clip(ink / hi * 255, 0, 255).astype(np.uint8)
    smooth = cv2.GaussianBlur(ink, (3, 3), 0) if noisy else ink
    otsu, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = np.where(smooth >= max(otsu, 45), 255, 0).astype(np.uint8)
    # Strip dark page/window border bars before closing so they never fuse with adjacent digits
    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(binary)
    H, W = binary.shape
    for i in range(1, n_cc):
        x, y, w, h, _ = cc_stats[i]
        if (x == 0 or y == 0 or x + w == W or y + h == H) and (h >= 0.85 * H or w >= 0.85 * W):
            binary[cc_lbl == i] = 0
    if noisy:
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return bgr, ink, binary


def _split(x, y, mask, ref, depth=0):
    """Tighten a digit mask; split touching digits at the weakest column if the blob is too wide."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    x, y = x + int(xs.min()), y + int(ys.min())
    h, w = mask.shape
    if depth < 2 and w > max(1.75 * ref, 1.55 * h):
        cols = (mask > 0).sum(0)
        cut = w // 4 + int(np.argmin(cols[w // 4: 3 * w // 4]))
        if cols[cut] <= 0.12 * cols.max():
            return _split(x, y, mask[:, :cut], ref, depth + 1) + _split(x + cut, y, mask[:, cut:], ref, depth + 1)
    return [((x, y, w, h), mask)]


def _contours_dist(cnts_a, cnts_b):
    """Exact minimum Euclidean pixel distance between two sets of contours."""
    pts_a = np.vstack(cnts_a).reshape(-1, 2).astype(np.float32)
    pts_b = np.vstack(cnts_b).reshape(-1, 2).astype(np.float32)
    d2 = ((pts_a[:, None, :] - pts_b[None, :, :]) ** 2).sum(-1)
    return float(np.sqrt(d2.min()))


def segment(binary, ink):
    """Return [(box, own_mask)] per digit in reading order (lines top->bottom, digits left->right)."""
    H, W = binary.shape
    comps = []
    for c in cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        px = int((binary[y:y + h, x:x + w] > 0).sum())
        if w < 0.85 * W and h < 0.85 * H and max(w, h) >= 2 and px >= 4:
            comps.append((x, y, w, h, px, c))
    if not comps:
        return []

    max_h = max(c[3] for c in comps)
    tall = [c for c in comps if c[3] >= 0.38 * max_h]
    ref = float(np.median([c[3] for c in tall]))
    band_top = min(c[1] for c in tall) - 0.45 * ref
    band_bot = max(c[1] + c[3] for c in tall) + 0.45 * ref

    kept = []
    for x, y, w, h, px, c in comps:
        edge = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
        peak = int(ink[y:y + h, x:x + w].max())
        fill = px / (w * h)
        is_digit = h >= 0.35 * ref and px >= max(10, 0.015 * ref * ref) and peak >= 85 and not (edge and h < 0.45 * ref)
        # Arabic zero '٠' is a small solid dot inside the writing band (pixel count avoids contourArea undercount)
        is_zero = (not edge and band_top <= y + h / 2 <= band_bot and h <= 0.65 * ref and w <= 1.2 * ref
                   and 0.25 <= w / h <= 3.5 and max(w, h) >= max(2, 0.035 * ref)
                   and px >= max(4, 0.0010 * ref * ref) and fill >= 0.35 and peak >= 115)
        if is_digit or is_zero:
            kept.append([x, y, w, h, px, [c]])

    # Merge only genuine broken fragments physically within ~3-5px of a taller digit (never separate digits or '٠' dots)
    merged = True
    while merged:
        merged = False
        for i, j in itertools.combinations(range(len(kept)), 2):
            a, b = kept[i], kept[j]
            small, big = (a, b) if a[4] <= b[4] else (b, a)
            if small[3] >= 0.72 * ref or small[4] >= 0.45 * big[4] or big[3] < 0.55 * ref:
                continue
            uw = max(a[0] + a[2], b[0] + b[2]) - min(a[0], b[0])
            uh = max(a[1] + a[3], b[1] + b[3]) - min(a[1], b[1])
            if uw <= 1.35 * ref and uh <= 1.40 * ref and _contours_dist(a[5], b[5]) <= max(3.5, 0.08 * ref):
                kept[i] = [min(a[0], b[0]), min(a[1], b[1]), uw, uh, a[4] + b[4], a[5] + b[5]]
                del kept[j]
                merged = True
                break

    items = []
    for x, y, w, h, _, contours in kept:
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, contours, -1, 255, -1, offset=(-x, -y))
        items += _split(x, y, mask & binary[y:y + h, x:x + w], ref)

    lines = []  # sort by horizontal center (x + w/2) so slanted overhangs don't invert reading order
    for it in sorted(items, key=lambda it: it[0][0] + it[0][2] / 2):
        cy = it[0][1] + it[0][3] / 2
        best = min(lines, key=lambda line: abs(line[-1][0] - cy), default=None)
        if best is not None and abs(best[-1][0] - cy) <= 0.65 * ref:
            best.append((cy, it))
        else:
            lines.append([(cy, it)])
    lines.sort(key=lambda line: np.mean([cy for cy, _ in line]))
    return [it for line in lines for _, it in line]


def normalize_crop(ink, binary, box, mask):
    """Keep only this digit's pixels, scale longest side to 20 px, center by mass in a 28x28 frame (MADBase format)."""
    x, y, w, h = box
    others = binary[y:y + h, x:x + w] & ~mask
    keep = cv2.dilate(mask, np.ones((3, 3), np.uint8)) & ~others
    crop = np.where(keep > 0, ink[y:y + h, x:x + w], 0).astype(np.float32)
    s = 20 / max(h, w)
    crop = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC).clip(0, 255)
    out = np.zeros((28, 28), np.float32)
    total = crop.sum()
    if total > 0:
        ys, xs = np.indices(crop.shape)
        oy = int(np.clip(round(13.5 - (ys * crop).sum() / total), 0, 28 - crop.shape[0]))
        ox = int(np.clip(round(13.5 - (xs * crop).sum() / total), 0, 28 - crop.shape[1]))
        out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        out *= 255 / out.max()
    return out.astype(np.uint8)


class NumberRecognizer:
    def __init__(self, model, device):
        self.model, self.device = model.to(device).eval(), device

    @torch.no_grad()
    def predict_image(self, bgr):
        t0 = time.perf_counter()
        bgr, ink, binary = preprocess(bgr)
        items = segment(binary, ink)
        boxes = [box for box, _ in items]
        crops = [normalize_crop(ink, binary, box, mask) for box, mask in items]
        digits, confs = "", []
        if crops:
            x = torch.from_numpy(np.stack(crops)).float().div(255).unsqueeze(1).to(self.device)
            probs = torch.softmax(self.model(x), 1).max(1)
            digits, confs = "".join(map(str, probs.indices.tolist())), probs.values.tolist()

        annotated = bgr.copy()
        for (x, y, w, h), d, c in zip(boxes, digits, confs):
            color = (40, 170, 60) if c >= 0.6 else (0, 140, 255)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            cv2.putText(annotated, f"{d} {c:.0%}", (x, max(16, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        return Result(digits, to_arabic(digits), confs, boxes, crops, binary, annotated, (time.perf_counter() - t0) * 1000)
