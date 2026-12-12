"""Matcher v2 for ELAN 04f3:0903: decide on fine ridge detail after sub-pixel alignment.

1. Candidate alignments probe->gallery touch: SIFT+RANSAC (matcher.align) and a brute-force rotation
   search with phase correlation. Candidates only need to be roughly right.
2. Refine each candidate with ECC (Euclidean, sub-pixel), masked to the finger area.
3. On the shared finger area compute
     n = correlation of the normalized images (coarse ridges), and
     f = correlation of the residual after removing the oriented-Gabor ridge pattern
         (pores, ridge-edge shape, small breaks: "level-3" detail).
   Different fingers can share coarse parallel ridges (n up to ~0.75 here) but not the fine detail
   (f <= ~0.32), while the same skin gives f ~0.6-0.85.
Score of a probe = max f over gallery touches and candidates with n >= N_MIN and enough overlap.
"""
import cv2
import numpy as np

import matcher
import minutiae

N_MIN = 0.80
MIN_OVERLAP = 1500       # px of shared finger area (out of 6400)
ANGLES = range(-30, 31, 3)
_win = cv2.createHanningWindow((80, 80), cv2.CV_32F)
_term = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)


class Feat(matcher.Feat):
    __slots__ = ('res',)

    def __init__(self, img):
        super().__init__(img)
        ridge, _ = minutiae.orientation(self.n)
        e = minutiae.enhance(self.n, ridge)
        e = e / (e.std() + 1e-6) * self.n.std()
        self.res = (self.n - e).astype(np.float32)


def _corr(a, b, m):
    a = a[m] - a[m].mean()
    b = b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def candidates(p, g):
    out = []
    M, inl = matcher.align(p, g)
    if M is not None:
        out.append(M)
    best = []
    for ang in ANGLES:
        R = cv2.getRotationMatrix2D((40, 40), float(ang), 1.0)
        rp = cv2.warpAffine(p.n, R, (80, 80))
        (sx, sy), resp = cv2.phaseCorrelate(g.n, rp, _win)
        for dx, dy in ((sx, sy), (-sx, -sy)):
            C = R.copy()
            C[:, 2] += (dx, dy)
            n, ov = matcher.overlap_ncc(p, g, C, min_px=MIN_OVERLAP)
            best.append((n, C))
    best.sort(key=lambda x: -x[0])
    out += [C for n, C in best[:2] if n > 0.4]
    return out


def refine(p, g, M):
    try:
        inv = cv2.invertAffineTransform(M).astype(np.float32)
        _, w = cv2.findTransformECC(g.n, p.n, inv, cv2.MOTION_EUCLIDEAN, _term, p.mask.astype(np.uint8), 3)
        return cv2.invertAffineTransform(w)
    except cv2.error:
        return M


def compare(p, g):
    """Best (f, n, overlap) of probe p against gallery touch g."""
    best = (0.0, 0.0, 0)
    for M in candidates(p, g):
        M = refine(p, g, M)
        ov = cv2.warpAffine(p.mask.astype(np.uint8), M, (80, 80), flags=cv2.INTER_NEAREST).astype(bool) & g.mask
        npx = int(ov.sum())
        if npx < MIN_OVERLAP:
            continue
        n = _corr(cv2.warpAffine(p.n, M, (80, 80)), g.n, ov)
        if n < N_MIN:
            continue
        f = _corr(cv2.warpAffine(p.res, M, (80, 80)), g.res, ov)
        if f > best[0]:
            best = (f, n, npx)
    return best


def score(probe, gallery):
    return max((compare(probe, g)[0] for g in gallery), default=0.0)
