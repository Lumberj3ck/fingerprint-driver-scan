"""Matcher v2 (minimal frozen design) for ELAN 04f3:0903.

Exact [0, 1] correlation scale, minimal C-friendly pipeline (no SIFT, no RANSAC, no skeletonize):
1. Extract foreground mask, locally-normalized ridges `n`, orientation field `ridge`, and two
   complementary fine-detail residuals:
     - `res` (r1): global Gabor residual at P=6.5 (Level-2 ridge-spacing/minutiae + Level-3).
     - `r2`: single-period (P=9.5) locally-projected Gabor residual `n - alpha(x,y) * e9`
       (cancels parallel-ridge waves so different fingers with matching parallel ridges drop to ~0).
2. Global alignment candidates (probe -> gallery): 64x64 half-res zero-padded masked FFT on `n`
   only across 13 rotations (-36..+36 deg, step 6 deg), taking top-2 distinct peaks with valid
   overlap. Probe FFT pack is built per `score()` call and never retained on `Feat` (low RAM).
3. Sub-pixel refinement: affine ECC on `n` (max stretch 1.08), falling back to Euclidean ECC if
   stretch exceeds the bound.
4. Score per pair: parameter-free geometric mean `sqrt(max(f1, 0) * max(f2, 0))` on the shared
   overlap (>= 1500 px) when coarse ridge correlation `n >= 0.50`.
5. Score vs gallery: `max` over gallery touches (exact [0, 1] scale).
"""
import cv2
import numpy as np

import fpdata
import matcher
import minutiae

N_MIN = 0.50             # coarse ridge-correlation gate
MIN_OVERLAP = 1500       # px of shared finger area (out of 6400)
MOTION = 'affine'        # 'affine' (with Euclidean fallback if stretch > MAX_STRETCH) or 'euclid'
MAX_STRETCH = 1.08       # max singular value for affine ECC
ECC_ITERS = 35           # max ECC iterations
ANGLES = list(range(-36, 37, 6))
TOP_K = 2                # max FFT candidates refined per gallery touch
MIN_FFT = 0.25           # minimum coarse 64x64 masked NCC to refine
P2 = 9.5                 # sensor ridge period (px) for locally-projected residual r2
R2_SIGMA = 7.0           # local projection smoothing sigma (px)

_gabor_cache = {}
_SH64 = np.fft.fftfreq(64, d=1.0 / 64).astype(int)


def _gabor_bank(period, n_ori=16):
    key = (round(period, 2), n_ori)
    if key not in _gabor_cache:
        ks = max(11, min(int(2 * round(1.3 * period)) + 1, 29))
        bank = []
        for i in range(n_ori):
            th = i * np.pi / n_ori
            k = cv2.getGaborKernel((ks, ks), 0.54 * period, th + np.pi / 2, period, 1.0, 0, ktype=cv2.CV_32F)
            k = k - k.mean()
            k = k / (np.linalg.norm(k) + 1e-6)
            bank.append(k)
        _gabor_cache[key] = bank
    return _gabor_cache[key]


def _enhance_at(n, ridge, period, n_ori=16):
    bank = _gabor_bank(period, n_ori)
    resp = np.stack([cv2.filter2D(n, cv2.CV_32F, k) for k in bank])
    idx = np.round(ridge / (np.pi / n_ori)).astype(int) % n_ori
    return np.take_along_axis(resp, idx[None], 0)[0]


def _local_project(n, e, sigma):
    """Locally project oriented ridge carrier e out of n: r2 = n - alpha(x,y) * e."""
    ne = cv2.GaussianBlur(n * e, (0, 0), sigma)
    ee = cv2.GaussianBlur(e * e, (0, 0), sigma)
    alpha = np.clip(ne / (ee + 0.05), 0.0, 3.0)
    return (n - alpha * e).astype(np.float32)


class Feat:
    """Features for one 80x80 press image. SIFT/minutiae are lazy (only computed if mosaic.py asks)."""
    __slots__ = ('_img', 'mask', 'n', 'res', 'r2', 'gn_f', 'gm_f', '_pts', '_des', '_mnt')

    def __init__(self, img):
        self._img = img
        self.mask = matcher.foreground(img)
        self.n = fpdata.normalize(img).astype(np.float32)
        ridge, _ = minutiae.orientation(self.n)

        # r1 (res): original P=6.5 global Gabor residual
        e1 = _enhance_at(self.n, ridge, 6.5)
        e1 = e1 / (e1.std() + 1e-6) * self.n.std()
        self.res = (self.n - e1).astype(np.float32)

        # r2: single-period P=9.5 locally-projected residual (removes parallel-ridge leakage)
        e2 = _enhance_at(self.n, ridge, P2)
        self.r2 = _local_project(self.n, e2, R2_SIGMA)

        # Half-res 64x64 masked FFT for global alignment (stored compactly as complex64)
        mf = self.mask.astype(np.float32)
        n2 = cv2.resize(self.n, (40, 40), interpolation=cv2.INTER_AREA)
        m2 = (cv2.resize(mf, (40, 40), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
        self.gn_f = np.fft.rfft2(n2 * m2, (64, 64)).astype(np.complex64)
        self.gm_f = np.fft.rfft2(m2, (64, 64)).astype(np.complex64)

        self._pts = self._des = self._mnt = None

    def _ensure_sift(self):
        if self._pts is None:
            u8 = np.clip(128 + 40 * self.n, 0, 255).astype(np.uint8)
            big = cv2.resize(u8, None, fx=matcher.UP, fy=matcher.UP, interpolation=cv2.INTER_CUBIC)
            bigmask = cv2.resize(self.mask.astype(np.uint8) * 255, None, fx=matcher.UP, fy=matcher.UP,
                                 interpolation=cv2.INTER_NEAREST)
            kp, des = matcher._sift.detectAndCompute(big, bigmask)
            self._pts = np.float32([k.pt for k in kp]) / matcher.UP if kp else np.zeros((0, 2), np.float32)
            self._des = des

    @property
    def pts(self):
        self._ensure_sift()
        return self._pts

    @property
    def des(self):
        self._ensure_sift()
        return self._des

    @property
    def mnt(self):
        if self._mnt is None:
            self._mnt = minutiae.extract(self._img, self.mask)
        return self._mnt


def _make_pack(p):
    """Build rotated 64x64 probe FFTs once per verify call (not cached on Feat to avoid RAM growth)."""
    mf = p.mask.astype(np.float32)
    n2 = cv2.resize(p.n, (40, 40), interpolation=cv2.INTER_AREA)
    m2 = (cv2.resize(mf, (40, 40), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
    Rs, rnms, rms = [], [], []
    for ang in ANGLES:
        R2 = cv2.getRotationMatrix2D((20, 20), float(ang), 1.0)
        rn = cv2.warpAffine(n2, R2, (40, 40), flags=cv2.INTER_LINEAR, borderValue=0)
        rm = cv2.warpAffine(m2, R2, (40, 40), flags=cv2.INTER_NEAREST, borderValue=0)
        Rs.append(cv2.getRotationMatrix2D((40, 40), float(ang), 1.0))
        rnms.append(rn * rm)
        rms.append(rm)
    pf = np.conj(np.fft.rfft2(np.stack(rnms), (64, 64), axes=(-2, -1))).astype(np.complex64)
    pmf = np.conj(np.fft.rfft2(np.stack(rms), (64, 64), axes=(-2, -1))).astype(np.complex64)
    return ANGLES, Rs, pf, pmf


def _corr(a, b, m):
    a = a[m] - a[m].mean()
    b = b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def candidates(p, g, _pack=None):
    """Batched 64x64 zero-padded masked FFT search on normalized ridges n."""
    angs, Rs, pf, pmf = _make_pack(p) if _pack is None else _pack
    ov = np.fft.irfft2(g.gm_f[None] * pmf, (64, 64), axes=(-2, -1))
    valid = ov >= (MIN_OVERLAP / 4.0)
    if not np.any(valid):
        return []
    num = np.fft.irfft2(g.gn_f[None] * pf, (64, 64), axes=(-2, -1))
    smap = np.where(valid, num / np.maximum(ov, 1.0), -2.0)

    flat = smap.reshape(len(angs), -1)
    idxs = np.argmax(flat, axis=1)
    scs = flat[np.arange(len(angs)), idxs]
    order = np.argsort(-scs)
    out = []
    for k in order:
        if float(scs[k]) < MIN_FFT:
            break
        iy, ix = divmod(int(idxs[k]), 64)
        dy, dx = int(_SH64[iy]) * 2, int(_SH64[ix]) * 2
        ang = angs[k]
        if all(abs(ang - a0) > 8 or np.hypot(dx - x0, dy - y0) > 8 for a0, x0, y0, _ in out):
            C = Rs[k].copy()
            C[:, 2] += (dx, dy)
            out.append((ang, dx, dy, C))
            if len(out) >= TOP_K:
                break
    return [C for *_, C in out]


def refine(p, g, M):
    term = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, ECC_ITERS, 1e-4)
    try:
        inv = cv2.invertAffineTransform(M).astype(np.float32)
        mode = cv2.MOTION_AFFINE if MOTION == 'affine' else cv2.MOTION_EUCLIDEAN
        _, w = cv2.findTransformECC(g.n, p.n, inv, mode, term, p.mask.astype(np.uint8), 3)
        W = cv2.invertAffineTransform(w)
        if MOTION == 'affine':
            sv = np.linalg.svd(W[:, :2], compute_uv=False)
            if sv.max() > MAX_STRETCH or sv.min() < 1.0 / MAX_STRETCH:
                _, w2 = cv2.findTransformECC(g.n, p.n, inv, cv2.MOTION_EUCLIDEAN, term, p.mask.astype(np.uint8), 3)
                return cv2.invertAffineTransform(w2)
        return W
    except cv2.error:
        return M


def compare(p, g, _pack=None):
    """Best (score, n, overlap) of probe p against gallery touch g."""
    best = (0.0, 0.0, 0)
    for M in candidates(p, g, _pack=_pack):
        M = refine(p, g, M)
        ov = cv2.warpAffine(p.mask.astype(np.uint8), M, (80, 80), flags=cv2.INTER_NEAREST).astype(bool) & g.mask
        npx = int(ov.sum())
        if npx < MIN_OVERLAP:
            continue
        n = _corr(cv2.warpAffine(p.n, M, (80, 80)), g.n, ov)
        if n < N_MIN:
            continue
        f1 = _corr(cv2.warpAffine(p.res, M, (80, 80)), g.res, ov)
        f2 = _corr(cv2.warpAffine(p.r2, M, (80, 80)), g.r2, ov)
        sc = float(np.sqrt(max(f1, 0.0) * max(f2, 0.0)))
        if sc > best[0]:
            best = (sc, n, npx)
    return best


def score(probe, gallery):
    if not gallery:
        return 0.0
    pack = _make_pack(probe)
    return max((compare(probe, g, _pack=pack)[0] for g in gallery), default=0.0)
