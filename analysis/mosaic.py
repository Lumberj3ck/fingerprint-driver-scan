"""Enrollment graph / mosaic: place gallery touches in a common finger frame, then score a probe by
the total evidence of gallery matches that agree on where the probe lies in that frame.

A genuine probe typically matches several overlapping enrollment touches at one consistent position;
a chance match on parallel ridges usually agrees with nothing else.
"""
from collections import deque

import numpy as np

import matcher

EDGE_MIN = 8.0     # min pair score to trust a gallery-gallery registration
POS_TOL = 5.0      # px: probe position agreement in the mosaic frame
ROT_TOL = np.radians(8)


def to3(M):
    return np.vstack([M, [0, 0, 1]])


class Mosaic:
    def __init__(self, feats):
        self.g = feats
        n = len(feats)
        edges = {i: [] for i in range(n)}
        for i in range(n):
            for j in range(i + 1, n):
                r = matcher.pair_score(feats[i], feats[j])
                if r['score'] >= EDGE_MIN:
                    M, _ = matcher.align(feats[i], feats[j])     # i -> j
                    if M is not None:
                        edges[i].append((j, to3(M)))
                        edges[j].append((i, np.linalg.inv(to3(M))))
        # BFS: global transform A_i maps gallery-i coords -> component frame
        self.A = [None] * n
        self.comp = [-1] * n
        c = 0
        for root in range(n):
            if self.comp[root] >= 0:
                continue
            self.A[root], self.comp[root] = np.eye(3), c
            q = deque([root])
            while q:
                i = q.popleft()
                for j, Mij in edges[i]:
                    if self.comp[j] < 0:
                        # x_i = inv(Mij) x_j  ->  A_j = A_i @ inv(Mij)
                        self.A[j] = self.A[i] @ np.linalg.inv(Mij)
                        self.comp[j] = c
                        q.append(j)
            c += 1
        self.n_comp = c
        self.n_edges = sum(len(v) for v in edges.values()) // 2

    def score(self, probe, key='score'):
        hyps = []   # (component, x, y, rot, value)
        for i, g in enumerate(self.g):
            M, inl = matcher.align(probe, g)
            if M is None:
                continue
            r = matcher.pair_score(probe, g)
            if r[key] <= 0:
                continue
            P = self.A[i] @ to3(M)                     # probe -> component frame
            c = np.array([40.0, 40.0, 1.0])            # where the probe centre lands
            x, y = (P @ c)[:2]
            hyps.append((self.comp[i], x, y, np.arctan2(P[1, 0], P[0, 0]), r[key]))
        if not hyps:
            return 0.0
        best = 0.0
        for h in hyps:
            tot = 0.0
            for o in hyps:
                da = abs((h[3] - o[3] + np.pi) % (2 * np.pi) - np.pi)
                if o[0] == h[0] and np.hypot(h[1] - o[1], h[2] - o[2]) < POS_TOL and da < ROT_TOL:
                    tot += o[4]
            best = max(best, tot)
        return best


def layout(mo, feats):
    """Main (largest) piece of the mosaic in canvas coordinates.
    Returns (indices, list of 2x3 transforms gallery->canvas, (W, H), coverage mask)."""
    import cv2
    from collections import Counter
    main = Counter(mo.comp).most_common(1)[0][0]
    idx = [i for i in range(len(feats)) if mo.comp[i] == main]
    corners = np.array([[0, 0, 1], [80, 0, 1], [0, 80, 1], [80, 80, 1]], float).T
    pts = np.hstack([(mo.A[i] @ corners)[:2] for i in idx])
    x0, y0 = pts.min(1) - 2
    x1, y1 = pts.max(1) + 2
    W, H = int(x1 - x0), int(y1 - y0)
    T, cov = [], np.zeros((H, W), np.uint8)
    for i in idx:
        A = mo.A[i][:2].copy()
        A[:, 2] -= [x0, y0]
        T.append(A)
        cov |= cv2.warpAffine(feats[i].mask.astype(np.uint8), A, (W, H), flags=cv2.INTER_NEAREST)
    return idx, T, (W, H), cov.astype(bool)


def render(mo, feats, path, scale=3):
    """Save the stitched fingerprint of the main piece as a PNG."""
    import cv2
    idx, T, (W, H), _ = layout(mo, feats)
    acc = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    for i, A in zip(idx, T):
        m = feats[i].mask.astype(np.float32)
        acc += cv2.warpAffine(feats[i].n * m, A, (W, H))
        wsum += cv2.warpAffine(m, A, (W, H))
    img = np.where(wsum > 0.3, acc / np.maximum(wsum, 1e-3), 0)
    u8 = np.clip(128 + 60 * img, 0, 255).astype(np.uint8)
    u8[wsum <= 0.3] = 30
    cv2.imwrite(path, cv2.resize(u8, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
