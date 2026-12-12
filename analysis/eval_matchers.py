#!/usr/bin/env python3
"""Compare matchers for small partial prints from the ELAN 04f3:0903 (80x80).

Gallery: right-index-enroll touches. Genuine probes: right-index-verify + right-index.
Impostor probes: every other label (e.g. left-index). Score of a probe = max over the gallery.
Reports FRR at a few FAR levels and the EER. Small datasets give rough numbers only.
"""
import sys
import time

import cv2
import numpy as np

import fpdata

UP = 3  # upscale factor for keypoint detection on the tiny 80x80 images


# ---------------------------------------------------------------- SIFT + RANSAC
_sift = cv2.SIFT_create(contrastThreshold=0.02, edgeThreshold=8)


def sift_feats(img):
    u8 = fpdata.to_u8(img)
    big = cv2.resize(u8, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    kp, des = _sift.detectAndCompute(big, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return pts, des


def sift_score(a, b):
    pa, da = a
    pb, db = b
    if da is None or db is None or len(da) < 3 or len(db) < 3:
        return 0.0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    if len(good) < 4:
        return float(len(good))
    src = np.float32([pa[g.queryIdx] for g in good])
    dst = np.float32([pb[g.trainIdx] for g in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5 * UP,
                                         maxIters=2000, confidence=0.995)
    if M is None:
        return 0.0
    scale = np.hypot(M[0, 0], M[1, 0])
    if not 0.85 < scale < 1.15:          # same sensor, same resolution: no real scale change
        return 0.0
    return float(inl.sum())


# ---------------------------------------------------------------- correlation
ANGLES = np.arange(-30, 31, 3)
MIN_OVERLAP = 0.35


def corr_feats(img):
    n = fpdata.normalize(img).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 0.8)
    return n


def _ncc_at(a, b, dx, dy):
    """Normalized correlation of a and b shifted by (dx,dy) on their overlap."""
    h, w = a.shape
    dx, dy = int(round(dx)), int(round(dy))
    x0, x1 = max(0, dx), min(w, w + dx)
    y0, y1 = max(0, dy), min(h, h + dy)
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) < MIN_OVERLAP * w * h:
        return -1.0
    pa = a[y0:y1, x0:x1]
    pb = b[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    pa = pa - pa.mean()
    pb = pb - pb.mean()
    return float((pa * pb).sum() / (np.sqrt((pa * pa).sum() * (pb * pb).sum()) + 1e-6))


_win = cv2.createHanningWindow((fpdata.W, fpdata.H), cv2.CV_32F)


def corr_score(probe, gal):
    h, w = probe.shape
    c = (w / 2, h / 2)
    best = -1.0
    for ang in ANGLES:
        R = cv2.getRotationMatrix2D(c, float(ang), 1.0)
        rp = cv2.warpAffine(probe, R, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        (sx, sy), _ = cv2.phaseCorrelate(gal, rp, _win)
        # phaseCorrelate gives shift of rp relative to gal; check both sign conventions
        for dx, dy in ((sx, sy), (-sx, -sy)):
            best = max(best, _ncc_at(gal, rp, dx, dy))
    return best


# ---------------------------------------------------------------- evaluation
def evaluate(name, feat, score, gallery, genuine, impostor):
    t0 = time.time()
    gf = [feat(img) for _, img in gallery]
    def probe_score(img):
        f = feat(img)
        return max(score(f, g) for g in gf)
    gs = np.array([probe_score(img) for _, img in genuine])
    im = np.array([probe_score(img) for _, img in impostor])
    dt = time.time() - t0
    thr = np.unique(np.concatenate([gs, im]))
    best_eer, eer_thr = 1.0, None
    rows = []
    for t in thr:
        far = np.mean(im >= t)
        frr = np.mean(gs < t)
        if abs(far - frr) < best_eer or eer_thr is None:
            best_eer, eer_thr = abs(far - frr), (t, far, frr)
    t_far0 = im.max() + 1e-9            # lowest threshold that rejects every impostor
    frr_far0 = np.mean(gs < t_far0)
    print(f'\n== {name}  ({dt:.1f}s for {len(genuine) + len(impostor)} probes x {len(gallery)} gallery)')
    print(f'   genuine scores : min {gs.min():.3f}  median {np.median(gs):.3f}  max {gs.max():.3f}')
    print(f'   impostor scores: min {im.min():.3f}  median {np.median(im):.3f}  max {im.max():.3f}')
    t, far, frr = eer_thr
    print(f'   ~EER threshold {t:.3f}: FAR {far:.0%}  FRR {frr:.0%}')
    print(f'   FAR = 0% (threshold just above best impostor {im.max():.3f}): FRR {frr_far0:.0%}'
          f'  ({int(round(frr_far0 * len(gs)))}/{len(gs)} genuine rejected)')
    return gs, im


def main():
    gallery = fpdata.load_label('right-index-enroll')
    genuine = fpdata.load_label('right-index-verify') + fpdata.load_label('right-index')
    others = [l for l in ('left-index', 'right-middle', 'left-middle', 'right-thumb') ]
    impostor = sum((fpdata.load_label(l) for l in others), [])
    print(f'gallery {len(gallery)}, genuine probes {len(genuine)}, impostor probes {len(impostor)}')
    which = sys.argv[1:] or ['sift', 'corr']
    if 'sift' in which:
        evaluate('SIFT keypoints + RANSAC (inliers)', sift_feats, sift_score, gallery, genuine, impostor)
    if 'corr' in which:
        evaluate('Rotation search + phase correlation (NCC)', corr_feats, corr_score, gallery, genuine, impostor)


if __name__ == '__main__':
    main()
