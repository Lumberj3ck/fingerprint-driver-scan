"""Load ELAN 04f3:0903 captures from dataset/<label>/<session>/touchNN/frameNN.raw.

Each touch -> best frame (sharpest frame with clear finger contact), background-subtracted, as float32 80x80.
"""
import glob
import os

import numpy as np

W = H = 80
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset')


def load_raw(path):
    return np.fromfile(path, dtype='<u2').astype(np.float32).reshape(H, W)


def sharpness(d):
    return float(np.mean(np.diff(d, axis=1) ** 2) + np.mean(np.diff(d, axis=0) ** 2))


def best_frame(touch_dir, bg):
    best, best_s = None, -1.0
    for f in sorted(glob.glob(os.path.join(touch_dir, 'frame*.raw'))):
        d = load_raw(f) - bg
        if np.mean(np.abs(d)) < 200:      # no / weak contact
            continue
        s = sharpness(d)
        if s > best_s:
            best, best_s = d, s
    return best


def excluded():
    path = os.path.join(ROOT, 'EXCLUDED.txt')
    if not os.path.exists(path):
        return set()
    return {l.strip() for l in open(path) if l.strip() and not l.startswith('#')}


def load_label(label):
    """All touches of all sessions of a label -> list of (name, image). Skips dataset/EXCLUDED.txt."""
    skip = excluded()
    out = []
    for sess in sorted(glob.glob(os.path.join(ROOT, label, '*'))):
        bg = load_raw(os.path.join(sess, 'background.raw'))
        for t in sorted(glob.glob(os.path.join(sess, 'touch*'))):
            if f'{label}/{os.path.basename(sess)}/{os.path.basename(t)}' in skip:
                continue
            img = best_frame(t, bg)
            if img is not None:
                out.append((f'{label}/{os.path.basename(sess)}/{os.path.basename(t)}', img))
    return out


def normalize(img, sigma=4.0):
    """Local contrast normalization -> roughly zero-mean, unit-variance ridges."""
    import cv2
    m = cv2.GaussianBlur(img, (0, 0), sigma)
    v = cv2.GaussianBlur((img - m) ** 2, (0, 0), sigma)
    return (img - m) / np.sqrt(v + 1e-3)


def to_u8(img):
    n = normalize(img)
    return np.clip(128 + 40 * n, 0, 255).astype(np.uint8)
