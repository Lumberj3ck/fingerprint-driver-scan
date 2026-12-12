#!/usr/bin/env python3
"""Evaluate mosaic consistency scoring (analysis/mosaic.py) vs best single match; same protocols as eval2."""
import numpy as np

import eval2
import fpdata
import matcher
import mosaic


def load(labels):
    out = []
    for l in labels:
        for n, img in fpdata.load_label(l):
            fg, sh = matcher.quality(img)
            if fg >= 0.35 and sh >= 200000:
                out.append(matcher.Feat(img))
    return out


def run(gal, gen, imp):
    mo = mosaic.Mosaic(gal)
    res = {}
    for name, f in (('single', lambda p: matcher.match(p, gal, 'score')[0]), ('mosaic', mo.score)):
        res[name] = eval2.metrics([f(p) for p in gen], [f(p) for p in imp])
    return res, mo


enroll = load(['right-index-enroll'])
verify = load(['right-index-verify', 'right-index'])
imp = load(eval2.IMPOSTOR_LABELS)
r, mo = run(enroll, verify, imp)
print(f'Protocol A: mosaic has {mo.n_edges} links, {mo.n_comp} pieces from {len(enroll)} touches')
for k, (eer, frr0) in r.items():
    print(f'  {k:7s} EER {eer:5.1%}  FRR@FAR0 {frr0:5.1%}')
rng = np.random.default_rng(0)
allg = enroll + verify
acc = {'single': [], 'mosaic': []}
pieces = []
for _ in range(20):
    idx = rng.permutation(len(allg))
    r, mo = run([allg[i] for i in idx[:15]], [allg[i] for i in idx[15:]], imp)
    pieces.append(mo.n_comp)
    for k in acc:
        acc[k].append(r[k])
print(f'Protocol B (20 splits, mosaic pieces avg {np.mean(pieces):.1f})')
for k, v in acc.items():
    v = np.array(v)
    print(f'  {k:7s} EER {v[:, 0].mean():5.1%}  FRR@FAR0 {v[:, 1].mean():5.1%}  (worst split {v[:, 1].max():.0%})')
