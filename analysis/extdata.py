"""External fingerprint datasets (FVC2000/2002/2004 B, Neurotechnology samples) turned into
ELAN-0903-like 80x80 patches: rescaled so the ridge period matches our sensor, polarity matched
(ridges bright, like our background-subtracted frames), cropped inside the finger area.

Files: external/raw/<set>/<finger>_<impression>.tif (FVC) or <subject>_<finger>_<impression>.tif (Neuro).
"""
import glob
import os
import re

import cv2
import numpy as np

import fpdata

EXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'external', 'raw')
SETS = ['fvc2000_DB1_B', 'fvc2000_DB2_B', 'fvc2000_DB3_B', 'fvc2002_DB1_B', 'fvc2002_DB2_B', 'fvc2002_DB3_B',
        'fvc2004_DB1_B', 'fvc2004_DB2_B', 'fvc2004_DB3_B', 'neuro_crossmatch', 'neuro_uareu']
NEW_SETS = ['l3sf_R1', 'l3sf_R2', 'l3sf_R3', 'l3sf_R4', 'minex3_hq', 'fvs']
CLEAN_SETS = ['l3sf_R1', 'l3sf_R2', 'minex3_hq', 'fvs', 'neuro_uareu', 'neuro_crossmatch', 'fvc2002_DB2_B']


def _set_dir(name):
    if name.startswith('l3sf_'):
        return os.path.join(EXT, 'l3sf', 'L3SF_V2', 'L3-SF', name.split('_', 1)[1])
    return os.path.join(EXT, name)


def fingers(name):
    """-> {finger_id: [image (float32, ridges dark as stored) sorted by impression]}"""
    d = _set_dir(name)
    files = []
    for ext in ('*.tif', '*.png', '*.bmp'):
        files.extend(glob.glob(os.path.join(d, ext)))
    out = {}
    is_l3sf = name.startswith('l3sf_')
    for f in sorted(files):
        parts = re.findall(r'\d+', os.path.basename(f))
        if len(parts) < 2:
            continue
        if is_l3sf and len(parts) == 3:
            # <finger>_<session>_<imp>.png -> 10 impressions (session 1: 1..5, session 2: 6..10)
            fid = parts[0]
            imp = (int(parts[1]) - 1) * 5 + int(parts[2])
        else:
            fid, imp = '_'.join(parts[:-1]), int(parts[-1])
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        out.setdefault(fid, []).append((imp, img.astype(np.float32)))
    return {k: [i for _, i in sorted(v, key=lambda x: x[0])] for k, v in out.items()}


def ridge_period(img, mask=None):
    """Dominant ridge period (px) from the radial peak of the power spectrum of a central crop."""
    h, w = img.shape
    s = min(h, w, 192)
    y0, x0 = (h - s) // 2, (w - s) // 2
    c = img[y0:y0 + s, x0:x0 + s].astype(np.float32)
    c = (c - c.mean()) * cv2.createHanningWindow((s, s), cv2.CV_32F)
    N = 512                                   # zero-padding for a finer frequency grid
    P = np.abs(np.fft.fftshift(np.fft.fft2(c, (N, N)))) ** 2
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - N / 2, xx - N / 2)
    band = (r > N / 35) & (r < N / 3)        # periods between 3 and 35 px (supports 500-1200+ dpi)
    rb = np.round(r[band]).astype(int)
    prof = np.bincount(rb, P[band]) / np.maximum(np.bincount(rb), 1)
    k = int(np.argmax(prof))
    return N / k if k else np.nan


def foreground_big(img):
    """Finger area of a full-size external image: high local variance."""
    m = cv2.GaussianBlur(img, (0, 0), 6)
    v = cv2.GaussianBlur((img - m) ** 2, (0, 0), 8)
    return v > 0.25 * np.percentile(v, 90)


def patches(img, scale, n, rng, min_fg=0.95, invert=True):
    """Rescale an external image and cut up to n random 80x80 patches lying inside the finger."""
    im = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if invert:
        im = 255 - im
    fg = foreground_big(im).astype(np.float32)
    integ = cv2.integral(fg)
    H, W = im.shape
    cand = []
    for y in range(0, H - 80, 4):
        for x in range(0, W - 80, 4):
            s = integ[y + 80, x + 80] - integ[y, x + 80] - integ[y + 80, x] + integ[y, x]
            if s >= min_fg * 6400:
                cand.append((y, x))
    if not cand:
        return []
    pick = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
    out = []
    for i in pick:
        y, x = cand[i]
        p = im[y:y + 80, x:x + 80].astype(np.float32)
        out.append(((p - p.mean()) * 12.0 + 3000.0, (y, x)))   # ~ our dynamic range: contact level + ridges
    return out
