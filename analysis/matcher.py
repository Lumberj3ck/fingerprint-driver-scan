"""Candidate matcher for ELAN 04f3:0903 80x80 press images.

Pipeline per image: foreground mask (finger contact) -> local contrast normalization ->
SIFT keypoints on 3x upscale, only inside the mask.
Match: ratio-test SIFT matches -> RANSAC rigid(+tiny scale) transform -> verify by ridge
correlation of the aligned overlap. Score combines inlier count and overlap correlation.
"""
import cv2
import numpy as np

import fpdata
import minutiae

UP = 3
_sift = cv2.SIFT_create(contrastThreshold=0.02, edgeThreshold=8)


def foreground(img):
    """Finger-contact mask: smoothed |background-subtracted signal| above a fraction of its high level."""
    a = cv2.GaussianBlur(np.abs(img).astype(np.float32), (0, 0), 3)
    hi = np.percentile(a, 95)
    m = (a > 0.45 * hi).astype(np.uint8)
    m = cv2.erode(m, np.ones((5, 5), np.uint8))  # drop the unreliable rim at the finger edge
    return m.astype(bool)


def quality(img):
    """(foreground fraction, sharpness). Used to ask for a retry instead of matching junk."""
    return float(foreground(img).mean()), fpdata.sharpness(img)


class Feat:
    __slots__ = ('n', 'mask', 'pts', 'des', 'mnt')

    def __init__(self, img):
        self.mask = foreground(img)
        self.mnt = minutiae.extract(img, self.mask)
        self.n = fpdata.normalize(img).astype(np.float32)
        u8 = np.clip(128 + 40 * self.n, 0, 255).astype(np.uint8)
        big = cv2.resize(u8, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
        bigmask = cv2.resize(self.mask.astype(np.uint8) * 255, None, fx=UP, fy=UP, interpolation=cv2.INTER_NEAREST)
        kp, des = _sift.detectAndCompute(big, bigmask)
        self.pts = np.float32([k.pt for k in kp]) / UP if kp else np.zeros((0, 2), np.float32)
        self.des = des


_bf = cv2.BFMatcher(cv2.NORM_L2)


def align(p, g, ratio=0.8, reproj=2.0):
    """Return (2x3 transform probe->gallery, inlier count) or (None, 0)."""
    if p.des is None or g.des is None or len(p.des) < 3 or len(g.des) < 3:
        return None, 0
    good = [m[0] for m in _bf.knnMatch(p.des, g.des, k=2) if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    if len(good) < 4:
        return None, 0
    src = np.float32([p.pts[m.queryIdx] for m in good])
    dst = np.float32([g.pts[m.trainIdx] for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=reproj,
                                         maxIters=2000, confidence=0.995)
    if M is None or not 0.9 < np.hypot(M[0, 0], M[1, 0]) < 1.1:
        return None, 0
    return M, int(inl.sum())


def overlap_ncc(p, g, M, min_px=900):
    """Ridge correlation between gallery and the aligned probe, over the shared finger area."""
    h, w = g.n.shape
    wp = cv2.warpAffine(p.n, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    wm = cv2.warpAffine(p.mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)
    ov = wm & g.mask
    npx = int(ov.sum())
    if npx < min_px:
        return 0.0, npx
    a = wp[ov] - wp[ov].mean()
    b = g.n[ov] - g.n[ov].mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6)), npx


def pair_score(p, g):
    """Returns dict with inliers, ncc, overlap and the combined score."""
    M, inl = align(p, g)
    if M is None:
        return {'inl': 0, 'ncc': 0.0, 'ov': 0, 'score': 0.0, 'mp': 0, 'comb': 0.0}
    ncc, ov = overlap_ncc(p, g, M)
    score = inl * max(ncc, 0.0) ** 2
    mp = minutiae.pair(minutiae.transform(p.mnt, M), g.mnt)
    comb = score + MNT_WEIGHT * mp
    return {'inl': inl, 'ncc': ncc, 'ov': ov, 'score': score, 'mp': mp, 'comb': comb}


MNT_WEIGHT = 4.0


def match(probe, gallery, key='score'):
    """Probe Feat vs list of gallery Feats -> best value of `key` and the per-gallery results."""
    res = [pair_score(probe, g) for g in gallery]
    return max(r[key] for r in res), res
