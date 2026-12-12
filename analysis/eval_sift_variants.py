#!/usr/bin/env python3
"""Try improvements to the SIFT+RANSAC matcher on the 80x80 ELAN press images.

Variants: frame averaging (top-k sharpest frames per touch), Gabor ridge enhancement,
and gallery score fusion (sum of the top-n gallery scores instead of the max).
"""
import glob
import itertools
import os

import cv2
import numpy as np

import fpdata

UP = 3


def load_label_avg(label, k):
    """Like fpdata.load_label, but average the k sharpest contact frames of each touch."""
    out = []
    for sess in sorted(glob.glob(os.path.join(fpdata.ROOT, label, '*'))):
        bg = fpdata.load_raw(os.path.join(sess, 'background.raw'))
        for t in sorted(glob.glob(os.path.join(sess, 'touch*'))):
            fr = []
            for f in sorted(glob.glob(os.path.join(t, 'frame*.raw'))):
                d = fpdata.load_raw(f) - bg
                if np.mean(np.abs(d)) >= 200:
                    fr.append((fpdata.sharpness(d), d))
            if fr:
                fr.sort(key=lambda x: -x[0])
                out.append(np.mean([d for _, d in fr[:k]], axis=0))
    return out


_gabor = None


def gabor_enhance(img):
    """Orientation-adaptive enhancement: max response over a small Gabor bank (ridge period ~6-7 px)."""
    global _gabor
    if _gabor is None:
        _gabor = [cv2.getGaborKernel((15, 15), 3.0, th, 6.5, 0.6, 0, ktype=cv2.CV_32F)
                  for th in np.linspace(0, np.pi, 12, endpoint=False)]
        _gabor = [k - k.mean() for k in _gabor]
    n = fpdata.normalize(img).astype(np.float32)
    resp = np.stack([cv2.filter2D(n, cv2.CV_32F, k) for k in _gabor])
    idx = np.argmax(np.abs(resp), axis=0)
    out = np.take_along_axis(resp, idx[None], 0)[0]
    return out


_sift = cv2.SIFT_create(contrastThreshold=0.02, edgeThreshold=8)


def feats(img, enhance):
    src = gabor_enhance(img) if enhance else fpdata.normalize(img)
    u8 = np.clip(128 + 40 * src / (src.std() + 1e-6), 0, 255).astype(np.uint8)
    big = cv2.resize(u8, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    kp, des = _sift.detectAndCompute(big, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return pts, des


def score(a, b):
    pa, da = a
    pb, db = b
    if da is None or db is None or len(da) < 3 or len(db) < 3:
        return 0.0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    if len(good) < 4:
        return 0.0
    src = np.float32([pa[g.queryIdx] for g in good])
    dst = np.float32([pb[g.trainIdx] for g in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5 * UP,
                                         maxIters=2000, confidence=0.995)
    if M is None or not 0.85 < np.hypot(M[0, 0], M[1, 0]) < 1.15:
        return 0.0
    return float(inl.sum())


def metrics(gs, im):
    gs, im = np.asarray(gs), np.asarray(im)
    thr = np.unique(np.concatenate([gs, im]))
    eer = min((max(np.mean(im >= t), np.mean(gs < t)) for t in thr))
    frr0 = np.mean(gs <= im.max())
    return eer, frr0


def main():
    print(f'{"frames":>6} {"gabor":>5} {"fusion":>6} | {"EER":>5} {"FRR@FAR0":>8}')
    for k, enh, top in itertools.product([1, 5], [False, True], [1, 3]):
        gal = [feats(i, enh) for i in load_label_avg('right-index-enroll', k)]
        gen = [feats(i, enh) for i in load_label_avg('right-index-verify', k) + load_label_avg('right-index', k)]
        imp = [feats(i, enh) for l in ('left-index', 'right-middle', 'right-thumb', 'left-middle') for i in load_label_avg(l, k)]

        def ps(f):
            s = sorted((score(f, g) for g in gal), reverse=True)
            return sum(s[:top])
        gs = [ps(f) for f in gen]
        im = [ps(f) for f in imp]
        eer, frr0 = metrics(gs, im)
        print(f'{k:>6} {str(enh):>5} {top:>6} | {eer:>5.0%} {frr0:>8.0%}   '
              f'(genuine median {np.median(gs):.0f}, best impostor {max(im):.0f})')


if __name__ == '__main__':
    main()
