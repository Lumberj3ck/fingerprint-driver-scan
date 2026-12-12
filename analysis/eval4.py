#!/usr/bin/env python3
"""Evaluate matcher2 (fine-detail verification).
T: gallery = latest right-index-enroll session (coverage-guided, = templates/right-index.npz),
   genuine = every other right-index touch. B: random 15-touch galleries from all right-index touches.
Impostors: all non-right-index labels (EXCLUDED.txt respected)."""
import glob, os, time
import numpy as np
import fpdata, matcher, matcher2

ok = lambda i: matcher.quality(i)[0] >= 0.35 and matcher.quality(i)[1] >= 200000
def load(labels, sess=None):
    return [matcher2.Feat(i) for l in labels for n, i in fpdata.load_label(l) if ok(i) and (sess is None or sess(n))]
labels = sorted(os.path.basename(d) for d in glob.glob(os.path.join(fpdata.ROOT, '*')) if os.path.isdir(d))
imp_labels = [l for l in labels if not l.startswith('right-index')]
latest = sorted(glob.glob(os.path.join(fpdata.ROOT, 'right-index-enroll', '*')))[-1].split('/')[-1]
gal = load(['right-index-enroll'], lambda n: latest in n)
gen = load(['right-index-enroll'], lambda n: latest not in n) + load([l for l in labels if l.startswith('right-index') and l != 'right-index-enroll'])
imp = load(imp_labels)
t0 = time.time(); gs = np.array([matcher2.score(p, gal) for p in gen]); dt = (time.time() - t0) / len(gen)
im = np.array([matcher2.score(p, gal) for p in imp])
print(f'T: gallery {len(gal)} (enroll {latest}), genuine {len(gen)}, impostor {len(im)} from {imp_labels}; {dt*1000:.0f} ms/verify')
print(f'   impostor f: max {im.max():.2f}  top5 {np.round(np.sort(im)[-5:], 2)}')
print(f'   genuine  f: min {gs.min():.2f}  bottom5 {np.round(np.sort(gs)[:5], 2)}  median {np.median(gs):.2f}')
for thr in (0.40, 0.45, 0.50):
    print(f'   threshold {thr:.2f}: genuine rejected {np.mean(gs < thr):5.1%} ({(gs < thr).sum()}/{len(gs)}), wrong accepted {np.mean(im >= thr):.1%}')
allg = gal + gen; rng = np.random.default_rng(0); fr = []; imax = []
for _ in range(8):
    idx = rng.permutation(len(allg)); G = [allg[i] for i in idx[:15]]
    g2 = np.array([matcher2.score(allg[i], G) for i in idx[15:]]); i2 = np.array([matcher2.score(p, G) for p in imp])
    fr.append(np.mean(g2 < 0.45)); imax.append(i2.max())
print(f'B: random 15-touch galleries (8 splits): genuine rejected at 0.45: mean {np.mean(fr):.1%}, worst {max(fr):.1%}; best impostor per split max {max(imax):.2f}')
