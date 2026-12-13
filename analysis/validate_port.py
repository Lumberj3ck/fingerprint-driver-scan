#!/usr/bin/env python3
"""C port (ctest/libe0903.so, build with `make -C ctest`) vs the Python matcher2: features and per-probe scores
on the own dataset. Run after every matcher change; scores should agree to ~1e-3 with 0 decision differences."""
import ctypes, glob, os, sys, time
import multiprocessing as mp
import numpy as np
import fpdata, matcher
import importlib; m2 = importlib.import_module(os.environ.get('M2', 'matcher2'))   # M2=<module> for another variant

lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ctest', 'libe0903.so'))
lib.e0903_feat_size.restype = ctypes.c_size_t; lib.e0903_score.restype = ctypes.c_double
SZ = lib.e0903_feat_size(); NP = 6400
ok = lambda i: matcher.quality(i)[0] >= 0.35 and matcher.quality(i)[1] >= 200000

def cfeat(img):
    b = ctypes.create_string_buffer(SZ)
    lib.e0903_feat_compute(b, np.ascontiguousarray(img, np.float32).ctypes.data_as(ctypes.c_void_p))
    return b

def cfields(b):
    a = np.frombuffer(b.raw, np.float32, 3 * NP)
    return a[:NP].reshape(80, 80), a[NP:2 * NP].reshape(80, 80), a[2 * NP:].reshape(80, 80), \
        np.frombuffer(b.raw, np.uint8, NP, 12 * NP).reshape(80, 80)

def cscore(p, G):
    buf = ctypes.create_string_buffer(b''.join(g.raw for g in G), SZ * len(G))
    return lib.e0903_score(p, buf, len(G))

def load(labels, sess=None):
    return [(l + '/' + n, i.astype(np.float32)) for l in labels for n, i in fpdata.load_label(l) if ok(i) and (sess is None or sess(n))]

labels = sorted(os.path.basename(d) for d in glob.glob(os.path.join(fpdata.ROOT, '*')) if os.path.isdir(d))
latest = sorted(glob.glob(os.path.join(fpdata.ROOT, 'right-index-enroll', '*')))[-1].split('/')[-1]
gal = load(['right-index-enroll'], lambda n: latest in n)
probes = [x for x in load(labels) if not (x[0].startswith('right-index-enroll') and latest in x[0])]

def job(i):
    k, img = probes[i]
    pf, cf = m2.Feat(img), cfeat(img)
    n, r1, r2, m = cfields(cf)
    fd = (np.abs(n - pf.n).max(), np.abs(r1 - pf.res).max(), np.abs(r2 - pf.r2).max(), int((m != pf.mask).sum()))
    t0 = time.time(); cs = cscore(cf, CG); tc = time.time() - t0
    t0 = time.time(); ps = m2.score(pf, PG); tp = time.time() - t0
    return k, cs, ps, fd, tc, tp

CG = [cfeat(i) for _, i in gal]; PG = [m2.Feat(i) for _, i in gal]
if __name__ == '__main__':
    with mp.get_context('fork').Pool(10) as pool:
        res = pool.map(job, range(len(probes)), chunksize=2)
    cs = np.array([r[1] for r in res]); ps = np.array([r[2] for r in res]); d = cs - ps
    fd = np.array([r[3] for r in res])
    gen = np.array([r[0].startswith('right-index') for r in res])
    print(f'{len(res)} probes vs {len(gal)}-touch gallery')
    print(f'feature max |diff|: n {fd[:, 0].max():.2e}  r1 {fd[:, 1].max():.2e}  r2 {fd[:, 2].max():.2e}  mask px {int(fd[:, 3].max())}')
    print(f'score diff C-PY: mean {d.mean():+.4f}  mean|d| {np.abs(d).mean():.4f}  max|d| {np.abs(d).max():.3f}  >0.02: {(np.abs(d) > 0.02).sum()}')
    for thr in (0.50, 0.55):
        dd = [(r[0], r[1], r[2]) for r in res if (r[1] >= thr) != (r[2] >= thr)]
        print(f'decision differences at {thr}: {len(dd)} {dd}')
    for name, sel in (('genuine', gen), ('impostor', ~gen)):
        print(f'{name:8s} C: min {cs[sel].min():.3f} max {cs[sel].max():.3f} rejected/accepted@0.55 {(cs[sel] < .55).sum() if name == "genuine" else (cs[sel] >= .55).sum()}/{sel.sum()}   '
              f'PY: min {ps[sel].min():.3f} max {ps[sel].max():.3f}')
    worst = np.argsort(-np.abs(d))[:5]
    for o in worst: print(f'   {res[o][0]}  C {cs[o]:.3f}  PY {ps[o]:.3f}')
    print(f'time per verify (24 gallery, single core): C {np.median([r[4] for r in res]) * 1000:.0f} ms median, max {max(r[4] for r in res) * 1000:.0f};  PY {np.median([r[5] for r in res]) * 1000:.0f} ms')
