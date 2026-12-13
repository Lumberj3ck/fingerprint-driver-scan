#!/usr/bin/env python3
"""Same protocols as eval4.py (T: fixed enroll gallery, B: 8 random 15-touch galleries, seed 0) for
  C  = shipped driver matcher (ctest/libe0903.so, threshold 0.55)
  PY = current analysis/matcher2.py
and names of the top impostors so suspicious ones can be inspected."""
import ctypes, glob, os, sys
import multiprocessing as mp
import numpy as np
import fpdata, matcher
# snapshot of agy's matcher2 (the live file may change while this runs)
sys.path.insert(0, '/tmp/claude-1000/s/838490135253/scratchpad'); import importlib; matcher2 = importlib.import_module(os.environ.get('M2', 'matcher2_agy_0153'))

LIB = os.path.join(os.path.dirname(__file__), '..', 'ctest', 'libe0903.so')
which = sys.argv[1]
ok = lambda i: matcher.quality(i)[0] >= 0.35 and matcher.quality(i)[1] >= 200000

def load(labels, sess=None):
    return [(l + '/' + n, i.astype(np.float32)) for l in labels for n, i in fpdata.load_label(l) if ok(i) and (sess is None or sess(n))]

labels = sorted(os.path.basename(d) for d in glob.glob(os.path.join(fpdata.ROOT, '*')) if os.path.isdir(d))
imp_labels = [l for l in labels if not l.startswith('right-index')]
latest = sorted(glob.glob(os.path.join(fpdata.ROOT, 'right-index-enroll', '*')))[-1].split('/')[-1]
gal = load(['right-index-enroll'], lambda n: latest in n)
gen = load(['right-index-enroll'], lambda n: latest not in n) + load([l for l in labels if l.startswith('right-index') and l != 'right-index-enroll'])
imp = load(imp_labels)
allg = gal + gen

F = None
def init():
    global F, lib, SZ
    lib = ctypes.CDLL(LIB); lib.e0903_feat_size.restype = ctypes.c_size_t
    lib.e0903_score.restype = ctypes.c_double
    SZ = lib.e0903_feat_size()
    F = {}

def feat(key, img):
    if which == 'py':
        if key not in F: F[key] = matcher2.Feat(img)
        return F[key]
    if key not in F:
        b = ctypes.create_string_buffer(SZ)
        lib.e0903_feat_compute(b, np.ascontiguousarray(img).ctypes.data_as(ctypes.c_void_p))
        F[key] = b
    return F[key]

def score(job):
    (pk, pimg), G = job
    if which == 'py':
        return matcher2.score(feat(pk, pimg), [feat(k, i) for k, i in G])
    buf = ctypes.create_string_buffer(SZ * len(G))
    for j, (k, i) in enumerate(G):
        ctypes.memmove(ctypes.addressof(buf) + j * SZ, feat(k, i), SZ)
    return lib.e0903_score(feat(pk, pimg), buf, len(G))

if __name__ == '__main__':
    with mp.Pool(8, initializer=init) as pool:
        run = lambda probes, G: np.array(pool.map(score, [(p, G) for p in probes], chunksize=2))
        gs, im = run(gen, gal), run(imp, gal)
        print(f'[{which}] T: gallery {len(gal)}, genuine {len(gen)}, impostor {len(imp)}')
        print(f'   genuine min {gs.min():.2f} bottom5 {np.round(np.sort(gs)[:5], 2)} median {np.median(gs):.2f}')
        print(f'   impostor max {im.max():.2f} top5 {np.round(np.sort(im)[-5:], 2)}')
        for o in np.argsort(-im)[:3]: print(f'      {im[o]:.2f}  {imp[o][0]}')
        for o in np.argsort(gs)[:3]: print(f'      gen {gs[o]:.2f}  {gen[o][0]}')
        rng = np.random.default_rng(0); worst = []
        for s in range(8):
            idx = rng.permutation(len(allg)); G = [allg[i] for i in idx[:15]]
            g2 = run([allg[i] for i in idx[15:]], G); i2 = run(imp, G)
            o = int(np.argmax(i2))
            print(f'   B split {s}: genuine scores sorted low {np.round(np.sort(g2)[:4], 2)}  impostor max {i2[o]:.2f} ({imp[o][0]})')
            worst.append((g2, i2))
        for thr in ((0.45, 0.50, 0.55) if which == 'c' else (0.40, 0.45, 0.50)):
            fr = [np.mean(g < thr) for g, _ in worst]; fa = [np.mean(i >= thr) for _, i in worst]
            print(f'   B thr {thr:.2f}: genuine rejected mean {np.mean(fr):.1%} worst {max(fr):.1%}; impostor accepted mean {np.mean(fa):.2%} worst {max(fa):.2%}')
