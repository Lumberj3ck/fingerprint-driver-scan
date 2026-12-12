"""Minutiae extraction for 80x80 ELAN press images.

orientation field (structure tensor) -> oriented Gabor enhancement -> binarize -> skeleton (2x upscale)
-> crossing number -> cleanup. Minutia = (x, y, theta, type) in original-pixel coordinates;
theta is the local ridge orientation in [0, pi) (direction-free, robust and enough for pairing).
"""
import cv2
import numpy as np
from skimage.morphology import skeletonize

import fpdata

PERIOD = 6.5  # ridge period in pixels (measured from the images: ~6-7 px)
N_ORI = 16
_kernels = None


def orientation(n, sigma=4.0):
    gx = cv2.Sobel(n, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(n, cv2.CV_32F, 0, 1, ksize=3)
    gxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
    gyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    gxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    # gradient direction; ridges run perpendicular to it
    theta_g = 0.5 * np.arctan2(2 * gxy, gxx - gyy)
    coh = np.sqrt((gxx - gyy) ** 2 + 4 * gxy ** 2) / (gxx + gyy + 1e-6)
    ridge = (theta_g + np.pi / 2) % np.pi
    return ridge, coh


def enhance(n, ridge):
    global _kernels
    if _kernels is None:
        _kernels = []
        for i in range(N_ORI):
            th = i * np.pi / N_ORI
            # OpenCV's theta is the normal to the stripes -> ridge orientation + pi/2
            ks = int(2 * round(1.3 * PERIOD)) + 1          # 17 px at PERIOD 6.5
            k = cv2.getGaborKernel((ks, ks), 0.54 * PERIOD, th + np.pi / 2, PERIOD, 1.0, 0, ktype=cv2.CV_32F)
            _kernels.append(k - k.mean())
    resp = np.stack([cv2.filter2D(n, cv2.CV_32F, k) for k in _kernels])
    idx = np.round(ridge / (np.pi / N_ORI)).astype(int) % N_ORI
    return np.take_along_axis(resp, idx[None], 0)[0]


def extract(img, mask):
    """Returns array (k, 4): x, y, theta, type (1 ending, 3 bifurcation)."""
    n = fpdata.normalize(img).astype(np.float32)
    ridge, coh = orientation(n)
    e = enhance(n, ridge)
    up = 2
    eb = cv2.resize(e, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    sk = skeletonize(eb > 0).astype(np.uint8)
    # crossing number on the 8-neighbourhood
    p = np.pad(sk, 1)
    nb = [p[0:-2, 1:-1], p[0:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, 0:-2], p[1:-1, 0:-2], p[0:-2, 0:-2]]
    cn = sum(np.abs(nb[i].astype(int) - nb[(i + 1) % 8].astype(int)) for i in range(8)) // 2
    ys, xs = np.nonzero(sk & ((cn == 1) | (cn == 3)))
    inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)  # away from finger edge
    pts = []
    for y, x in zip(ys, xs):
        ox, oy = x / up, y / up
        ix, iy = int(round(ox)), int(round(oy))
        if not (4 <= ix < fpdata.W - 4 and 4 <= iy < fpdata.H - 4) or not inner[iy, ix] or coh[iy, ix] < 0.3:
            continue
        pts.append((ox, oy, ridge[iy, ix], cn[y, x]))
    pts = np.array(pts, np.float32).reshape(-1, 4)
    # cleanup: minutiae closer than ~half a ridge period are mostly skeleton artefacts (spurs, breaks, bridges)
    if len(pts) > 1:
        d = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
        np.fill_diagonal(d, np.inf)
        pts = pts[d.min(axis=1) > 0.6 * PERIOD]
    return pts


def transform(pts, M):
    if len(pts) == 0:
        return pts
    xy = pts[:, :2] @ M[:, :2].T + M[:, 2]
    rot = np.arctan2(M[1, 0], M[0, 0])
    th = (pts[:, 2] + rot) % np.pi
    return np.column_stack([xy, th, pts[:, 3]])


def pair(pa, pb, dist=4.0, ang=np.radians(22)):
    """Greedy one-to-one pairing count of already-aligned minutiae."""
    if len(pa) == 0 or len(pb) == 0:
        return 0
    d = np.hypot(pa[:, None, 0] - pb[None, :, 0], pa[:, None, 1] - pb[None, :, 1])
    da = np.abs(pa[:, None, 2] - pb[None, :, 2])
    da = np.minimum(da, np.pi - da)
    ok = (d < dist) & (da < ang)
    cost = np.where(ok, d, np.inf)
    used_a, used_b, n = set(), set(), 0
    for i, j in sorted(zip(*np.nonzero(ok)), key=lambda ij: cost[ij]):
        if i not in used_a and j not in used_b:
            used_a.add(i), used_b.add(j)
            n += 1
    return n
