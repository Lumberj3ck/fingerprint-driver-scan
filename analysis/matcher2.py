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

N_MIN = 0.50             # coarse ridge-correlation gate (tuned on external data: 0.8 rejected distorted genuine pairs)
MIN_OVERLAP = 1500       # px of shared finger area (out of 6400)
MOTION = 'affine'        # 'euclid' or 'affine' ECC refinement; affine absorbs slight skin stretch (limited to 12%)
BLOCK = 0                # >0: fine-detail correlation per BLOCKxBLOCK block with local +-SHIFT px re-alignment
SHIFT = 2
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


def _block_f(wr, gr, ov):
    """Mean fine-detail correlation over blocks, each re-aligned by up to +-SHIFT px (absorbs skin distortion)."""
    vals, wts = [], []
    step = BLOCK // 2
    for y in range(0, 80 - BLOCK + 1, step):
        for x in range(0, 80 - BLOCK + 1, step):
            m = ov[y:y + BLOCK, x:x + BLOCK]
            if m.sum() < 0.6 * BLOCK * BLOCK:
                continue
            gb = gr[y:y + BLOCK, x:x + BLOCK]
            best = -1.0
            for dy in range(-SHIFT, SHIFT + 1):
                for dx in range(-SHIFT, SHIFT + 1):
                    y0, x0 = y + dy, x + dx
                    if y0 < 0 or x0 < 0 or y0 + BLOCK > 80 or x0 + BLOCK > 80:
                        continue
                    best = max(best, _corr(wr[y0:y0 + BLOCK, x0:x0 + BLOCK], gb, m))
            vals.append(best)
            wts.append(m.sum())
    if not vals:
        return 0.0
    return float(np.average(vals, weights=wts))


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
        mode = cv2.MOTION_AFFINE if MOTION == 'affine' else cv2.MOTION_EUCLIDEAN
        _, w = cv2.findTransformECC(g.n, p.n, inv, mode, _term, p.mask.astype(np.uint8), 3)
        W = cv2.invertAffineTransform(w)
        if MOTION == 'affine':          # reject implausible stretch (>12%) or shear
            sv = np.linalg.svd(W[:, :2], compute_uv=False)
            if sv.max() > 1.12 or sv.min() < 0.88:
                return M
        return W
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
        wr = cv2.warpAffine(p.res, M, (80, 80))
        f = _block_f(wr, g.res, ov) if BLOCK else _corr(wr, g.res, ov)
        if f > best[0]:
            best = (f, n, npx)
    return best


def score(probe, gallery):
    return max((compare(probe, g)[0] for g in gallery), default=0.0)
