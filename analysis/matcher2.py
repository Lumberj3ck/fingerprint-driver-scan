"""Matcher v2 (upgraded) for ELAN 04f3:0903: joint masked-FFT alignment + dual-residual verification.

Pipeline per 80x80 partial press image:
1. Extract foreground mask, locally-normalized ridges `n`, orientation field `ridge`, and two
   complementary fine-detail residuals:
     - `res` (r1): global Gabor residual (P=6.5) capturing Level-2 ridge-spacing/minutiae + Level-3 detail.
     - `r2`: 2-frequency locally-projected Gabor residual (P=7.5, 10.5, sigma=8.0) removing variable-
       spacing parallel ridge waves so different fingers with parallel ridges cancel toward ~0.
2. Global alignment candidates (probe -> gallery): batched zero-padded masked FFT cross-correlation
   of `n + JOINT_W * r1_unit` across rotations (-42..+42 deg, step 6 deg). No SIFT, no RANSAC,
   no skeletonization (fast and directly portable to C).
3. Sub-pixel refinement: gated affine ECC on `n` (max stretch MAX_STRETCH=1.06, falling back to
   Euclidean ECC if exceeded) on top TOP_K candidates passing MIN_FFT.
4. Score per pair: geometric dual-residual fusion `sqrt(max(f1,0) * max(f2,0))` weighted by overlap
   confidence `sqrt(ov / (ov + OV_C))`, gated on `n >= N_MIN` and `ov >= MIN_OVERLAP`.
5. Score vs gallery: `top1 + TOP2_WEIGHT * top2` (rewards multi-touch template consistency).
"""
import cv2
import numpy as np

import fpdata
import matcher
import minutiae

N_MIN = 0.45             # coarse ridge-correlation gate
MIN_OVERLAP = 1500       # px of shared finger area (out of 6400)
MOTION = 'affine'        # 'euclid' or 'affine' ECC refinement (falls back to euclid if stretch > MAX_STRETCH)
MAX_STRETCH = 1.06       # max singular value deviation for affine ECC
ECC_ITERS = 25           # max ECC iterations
FFT_N = 64               # 64 (half-res 40x40, fast & C-friendly) or 128 (full-res 80x80)
ANGLES = list(range(-42, 43, 6))
JOINT_W = 1.0            # weight of residual correlation in joint FFT alignment search
TOP_K = 2                # max FFT candidates refined per gallery touch
MIN_FFT = 0.32           # gate ECC refinement on joint FFT peak score
RES2_SIGMA = 8.0         # local projection window sigma for r2 (2-freq Gabor carrier removal)
ALPHA = 0.50             # geometric fusion exponent: f1**ALPHA * f2**(1-ALPHA)
OV_C = 1000.0            # overlap-confidence shrinkage constant: sqrt(ov / (ov + OV_C))
TOP2_WEIGHT = 0.20       # multi-touch consistency bonus from 2nd-best gallery match

_gabor_cache = {}
_SHIFTS = {n: np.fft.fftfreq(n, d=1.0 / n).astype(int) for n in (64, 128)}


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


def _local_project_2(n, e1, e2, sigma):
    """Locally project 2-frequency oriented Gabor basis [e1, e2] out of n via 2x2 normal equations."""
    a11 = cv2.GaussianBlur(e1 * e1, (0, 0), sigma) + 0.05
    a22 = cv2.GaussianBlur(e2 * e2, (0, 0), sigma) + 0.05
    a12 = cv2.GaussianBlur(e1 * e2, (0, 0), sigma)
    b1 = cv2.GaussianBlur(n * e1, (0, 0), sigma)
    b2 = cv2.GaussianBlur(n * e2, (0, 0), sigma)
    det = a11 * a22 - a12 * a12 + 1e-6
    c1 = (a22 * b1 - a12 * b2) / det
    c2 = (-a12 * b1 + a11 * b2) / det
    return (n - c1 * e1 - c2 * e2).astype(np.float32)


class Feat:
    """Features for one 80x80 press image. SIFT/minutiae are computed lazily only if mosaic.py asks."""
    __slots__ = ('_img', 'mask', 'n', 'ridge', 'res', 'r2', '_r1u',
                 'gn_f', 'gr_f', 'gm_f', '_fft_n', '_p_pack',
                 '_pts', '_des', '_mnt')

    def __init__(self, img):
        self._img = img
        self.mask = matcher.foreground(img)
        self.n = fpdata.normalize(img).astype(np.float32)
        self.ridge, _ = minutiae.orientation(self.n)

        # r1 (res): global Gabor residual at P=6.5
        e1 = _enhance_at(self.n, self.ridge, 6.5)
        e1 = e1 / (e1.std() + 1e-6) * self.n.std()
        self.res = (self.n - e1).astype(np.float32)

        # r2: 2-frequency locally-projected residual (kills parallel-ridge leakage across spacings)
        ea = _enhance_at(self.n, self.ridge, 7.5)
        eb = _enhance_at(self.n, self.ridge, 10.5)
        self.r2 = _local_project_2(self.n, ea, eb, sigma=RES2_SIGMA)

        r1s = float(self.res[self.mask].std()) if self.mask.any() else 1.0
        self._r1u = (self.res / (r1s + 1e-6)).astype(np.float32)

        mf = self.mask.astype(np.float32)
        self._fft_n = FFT_N
        if FFT_N == 64:
            n2 = cv2.resize(self.n, (40, 40), interpolation=cv2.INTER_AREA)
            m2 = (cv2.resize(mf, (40, 40), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
            r2d = cv2.resize(self._r1u, (40, 40), interpolation=cv2.INTER_AREA)
            self.gn_f = np.fft.rfft2(n2 * m2, (64, 64)).astype(np.complex64)
            self.gr_f = np.fft.rfft2(r2d * m2, (64, 64)).astype(np.complex64)
            self.gm_f = np.fft.rfft2(m2, (64, 64)).astype(np.complex64)
        else:
            self.gn_f = np.fft.rfft2(self.n * mf, (128, 128)).astype(np.complex64)
            self.gr_f = np.fft.rfft2(self._r1u * mf, (128, 128)).astype(np.complex64)
            self.gm_f = np.fft.rfft2(mf, (128, 128)).astype(np.complex64)

        self._p_pack = None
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

    def _rot_pack(self):
        if self._p_pack is None:
            fft_n = self._fft_n
            mf = self.mask.astype(np.float32)
            Rs, rnms, rms, rrs = [], [], [], []
            if fft_n == 64:
                n2 = cv2.resize(self.n, (40, 40), interpolation=cv2.INTER_AREA)
                m2 = (cv2.resize(mf, (40, 40), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
                r2d = cv2.resize(self._r1u, (40, 40), interpolation=cv2.INTER_AREA)
                for ang in ANGLES:
                    R2 = cv2.getRotationMatrix2D((20, 20), float(ang), 1.0)
                    rn = cv2.warpAffine(n2, R2, (40, 40), flags=cv2.INTER_LINEAR, borderValue=0)
                    rm = cv2.warpAffine(m2, R2, (40, 40), flags=cv2.INTER_NEAREST, borderValue=0)
                    rr = cv2.warpAffine(r2d, R2, (40, 40), flags=cv2.INTER_LINEAR, borderValue=0)
                    Rs.append(cv2.getRotationMatrix2D((40, 40), float(ang), 1.0))
                    rnms.append(rn * rm)
                    rms.append(rm)
                    rrs.append(rr * rm)
            else:
                for ang in ANGLES:
                    R = cv2.getRotationMatrix2D((40, 40), float(ang), 1.0)
                    rn = cv2.warpAffine(self.n, R, (80, 80), flags=cv2.INTER_LINEAR, borderValue=0)
                    rm = cv2.warpAffine(mf, R, (80, 80), flags=cv2.INTER_NEAREST, borderValue=0)
                    rr = cv2.warpAffine(self._r1u, R, (80, 80), flags=cv2.INTER_LINEAR, borderValue=0)
                    Rs.append(R)
                    rnms.append(rn * rm)
                    rms.append(rm)
                    rrs.append(rr * rm)
            pf = np.conj(np.fft.rfft2(np.stack(rnms), (fft_n, fft_n), axes=(-2, -1))).astype(np.complex64)
            pmf = np.conj(np.fft.rfft2(np.stack(rms), (fft_n, fft_n), axes=(-2, -1))).astype(np.complex64)
            prf = np.conj(np.fft.rfft2(np.stack(rrs), (fft_n, fft_n), axes=(-2, -1))).astype(np.complex64)
            self._p_pack = (ANGLES, Rs, pf, pmf, prf)
        return self._p_pack


def _corr(a, b, m):
    a = a[m] - a[m].mean()
    b = b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def candidates(p, g):
    """Batched zero-padded masked FFT search jointly over coarse ridges (n) and residual (r1)."""
    fft_n = p._fft_n
    scale = 2 if fft_n == 64 else 1
    sh = _SHIFTS[fft_n]
    angs, Rs, pf, pmf, prf = p._rot_pack()

    ov = np.fft.irfft2(g.gm_f[None] * pmf, (fft_n, fft_n), axes=(-2, -1))
    valid = ov >= (MIN_OVERLAP / (scale * scale))
    if not np.any(valid):
        return []
    num = np.fft.irfft2(g.gn_f[None] * pf, (fft_n, fft_n), axes=(-2, -1))
    if JOINT_W > 0:
        num = num + JOINT_W * np.fft.irfft2(g.gr_f[None] * prf, (fft_n, fft_n), axes=(-2, -1))
    smap = np.where(valid, num / np.maximum(ov, 1.0), -2.0)

    flat = smap.reshape(len(angs), -1)
    idxs = np.argmax(flat, axis=1)
    scs = flat[np.arange(len(angs)), idxs]
    order = np.argsort(-scs)
    out = []
    for k in order:
        sc = float(scs[k])
        if sc < MIN_FFT:
            break
        iy, ix = divmod(int(idxs[k]), fft_n)
        dy, dx = int(sh[iy]) * scale, int(sh[ix]) * scale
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


def compare(p, g):
    """Best (score, n, overlap) of probe p against gallery touch g."""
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
        f1 = _corr(cv2.warpAffine(p.res, M, (80, 80)), g.res, ov)
        f2 = _corr(cv2.warpAffine(p.r2, M, (80, 80)), g.r2, ov)
        if f1 <= 0.0 or f2 <= 0.0:
            sc = 0.0
        else:
            sc = float((f1 ** ALPHA) * (f2 ** (1.0 - ALPHA)))
            if OV_C > 0:
                sc *= float(np.sqrt(npx / (npx + OV_C)))
        if sc > best[0]:
            best = (sc, n, npx)
    return best


def score(probe, gallery):
    scs = sorted((compare(probe, g)[0] for g in gallery), reverse=True)
    if not scs:
        return 0.0
    if TOP2_WEIGHT > 0 and len(scs) >= 2:
        return scs[0] + TOP2_WEIGHT * scs[1]
    return scs[0]
