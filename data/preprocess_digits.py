#!/usr/bin/env python3
"""
Digit image preprocessing: page photo -> 28x28 white-on-black glyph.

Pipeline applied identically to every image:
  1. grayscale
  2. estimate the background with a grayscale closing and subtract it
     (removes the gray page tone and the uneven lighting)
  3. subtract the residual noise floor (70th percentile of the ink map)
  4. normalize contrast on the 99.5th percentile
  5. crop to the ink bounding box
  6. scale the longest side to 20 px, aspect ratio kept (LANCZOS)
  7. paste into a 28x28 frame centred on the ink centre of mass
     (white ink on black background)

Requirements:
    Python 3.9 or newer
    numpy
    Pillow
    scipy

Install:
    pip install numpy pillow scipy

Usage:
    python preprocess_digits.py --src my-images --out my-images-preprocessed
    python preprocess_digits.py --src my-images --out my-images-preprocessed --report report.json

--src must be the folder that directly contains the class folders 0-9.
The output keeps the original filenames with a .png extension, 28x28 grayscale.
"""

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage


def background(a):
    """Page tone under the ink: a grayscale closing fills in the dark strokes."""
    h, w = a.shape
    s = int(max(9, round(0.35 * min(h, w))))
    s += (s % 2 == 0)          # kernel must be odd
    return ndimage.grey_closing(a, size=s, mode='nearest')


def preprocess(path):
    """Return (PIL image 28x28 'L', info) or (None, info) when the source is unusable."""
    a = np.asarray(Image.open(path).convert('L')).astype(np.float32)
    h, w = a.shape

    ink = np.clip(background(a) - a, 0, None)      # ink is now positive
    if ink.max() < 3:
        return None, {'reason': 'flat image, no ink found', 'size': [w, h]}

    ink = np.clip(ink - np.percentile(ink, 70), 0, None)   # noise floor
    if ink.max() < 1:
        return None, {'reason': 'ink below the noise floor', 'size': [w, h]}

    ink = np.clip(ink / np.percentile(ink, 99.5) * 255.0, 0, 255)   # contrast

    threshold = max(12.0, 0.12 * 255.0)              # ink bounding box
    mask = ink > threshold
    if not mask.any():
        return None, {'reason': 'no pixel above the ink threshold', 'size': [w, h]}

    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if bw < 2 or bh < 2:
        return None, {'reason': 'ink bounding box too small (%dx%d)' % (bw, bh), 'size': [w, h]}

    touches = bool(x0 == 0 or y0 == 0 or x1 == w - 1 or y1 == h - 1)
    crop = ink[y0:y1 + 1, x0:x1 + 1]

    scale = 20.0 / max(bw, bh)                      # longest side -> 20 px
    nw = max(1, int(round(bw * scale)))
    nh = max(1, int(round(bh * scale)))
    c = np.asarray(
        Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8), 'L')
        .resize((nw, nh), Image.LANCZOS)
    ).astype(np.float32)

    total = c.sum()
    if total <= 0:
        return None, {'reason': 'empty ink after resize', 'size': [w, h]}

    cy = (c * np.arange(nh)[:, None]).sum() / total  # centre of mass
    cx = (c * np.arange(nw)[None, :]).sum() / total

    frame = np.zeros((28, 28), np.float32)
    oy = min(max(int(round(13.5 - cy)), 0), 28 - nh)
    ox = min(max(int(round(13.5 - cx)), 0), 28 - nw)
    frame[oy:oy + nh, ox:ox + nw] = c
    if frame.max() > 0:
        frame = frame / frame.max() * 255.0

    info = {'size': [w, h], 'bbox': [int(bw), int(bh)],
            'touches_source_edge': touches,
            'coverage_pct': round(float((frame > 63).mean() * 100), 1)}
    return Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8), 'L'), info


def class_dirs(src):
    names = [d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d))]
    numeric = [d for d in names if d.isdigit()]
    if not numeric:
        hint = ''
        if len(names) == 1:
            hint = ('\n"%s" contains only "%s". Point --src at "%s", not at its parent.'
                    % (src, names[0], os.path.join(src, names[0])))
        sys.exit('No class folders (0-9) found in %s.%s' % (src, hint))
    return sorted(numeric, key=int)


def main():
    ap = argparse.ArgumentParser(description='Preprocess digit photos into 28x28 white-on-black PNGs.')
    ap.add_argument('--src', required=True, help='folder that contains the class folders 0-9')
    ap.add_argument('--out', required=True, help='output folder (created)')
    ap.add_argument('--report', default=None, help='optional path for a JSON report')
    args = ap.parse_args()

    report = {'classes': {}, 'failed': [], 'warnings': []}
    for cls in class_dirs(args.src):
        out_dir = os.path.join(args.out, cls)
        os.makedirs(out_dir, exist_ok=True)
        files = sorted(f for f in os.listdir(os.path.join(args.src, cls))
                       if f.lower().endswith('.png'))
        written = 0
        for name in files:
            img, info = preprocess(os.path.join(args.src, cls, name))
            if img is None:
                report['failed'].append({'class': cls, 'file': name, **info})
                continue
            img.save(os.path.join(out_dir, os.path.splitext(name)[0] + '.png'))
            written += 1
            if info.get('touches_source_edge') or info.get('coverage_pct', 0) < 3:
                report['warnings'].append({'class': cls, 'file': name, **info})
        report['classes'][cls] = {'in': len(files), 'out': written}
        print('class %s: %d in, %d out' % (cls, len(files), written))

    print('total: %d in, %d out, %d failed'
          % (sum(v['in'] for v in report['classes'].values()),
             sum(v['out'] for v in report['classes'].values()),
             len(report['failed'])))
    if args.report:
        with open(args.report, 'w') as fh:
            json.dump(report, fh, indent=1)
        print('report written to', args.report)


if __name__ == '__main__':
    main()
