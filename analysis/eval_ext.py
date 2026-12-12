#!/usr/bin/env python3
"""Evaluate matcher2 on external datasets cut into ELAN-0903-like 80x80 patches.

Per external finger: gallery = 16 patches from impressions 1-4, genuine probes = 12 patches from
impressions 5-8, impostor probes = 1 patch from impressions 5-8 of up to 20 other fingers of the same set.
Also: every patch vs the user's real template (templates/right-index.npz) as a stranger attack.

Usage: eval_ext.py [--sets a,b] [--fingers N] [--set-param module.NAME=value ...]
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np

import extdata
import matcher2

OUR_PERIOD = 9.85
THR = 0.55
G = {}   # globals shared with forked workers


def build(set_name, max_fingers, seed=0):
    rng = np.random.default_rng(seed)
    F = extdata.fingers(set_name)
    per = np.nanmedian([extdata.ridge_period(im) for v in F.values() for im in v[:2]])
    scale = OUR_PERIOD / per
    ids = sorted(F)[:max_fingers]
    data = {}
    for fid in ids:
        imps = F[fid]
        gal = [p for im in imps[:4] for p, _ in extdata.patches(im, scale, 4, rng)]
        gen = [p for im in imps[4:8] for p, _ in extdata.patches(im, scale, 3, rng)]
        imp1 = [p for p, _ in extdata.patches(imps[4 + rng.integers(0, min(4, len(imps) - 4))], scale, 1, rng)]
        data[fid] = (gal, gen, imp1)
    return data, scale


def feat(img):
    return matcher2.Feat(img)


def finger_job(fid):
    gal, gen = G['feats'][fid][0], G['feats'][fid][1]
    others = [f for f in G['feats'] if f != fid]
    rng = np.random.default_rng(hash(fid) % 2**32)
    others = [others[i] for i in rng.permutation(len(others))[:20]]
    gs = [matcher2.score(p, gal) for p in gen]
    ims = [matcher2.score(G['feats'][o][2][0], gal) for o in others if G['feats'][o][2]]
    return fid, gs, ims


def stranger_job(i):
    return matcher2.score(G['all'][i], G['user'])


def apply_params(params):
    import importlib
    for p in params:
        k, v = p.split('=')
        mod, name = k.rsplit('.', 1)
        setattr(importlib.import_module(mod), name, type(getattr(importlib.import_module(mod), name))(eval(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', default=','.join(extdata.SETS))
    ap.add_argument('--fingers', type=int, default=20, help='max fingers per set')
    ap.add_argument('--set-param', action='append', default=[])
    ap.add_argument('--no-stranger', action='store_true')
    args = ap.parse_args()
    apply_params(args.set_param)
    pool_n = max(1, os.cpu_count() - 1)
    tot_g, tot_i, tot_s = [], [], []
    print(f'{"set":18s} {"fing":>4s} {"scale":>5s} | {"gen med":>7s} {"FRR@.55":>7s} | {"imp max":>7s} {"FAR@.55":>7s} | {"EER":>5s}')
    for s in args.sets.split(','):
        t0 = time.time()
        data, scale = build(s, args.fingers)
        flat = [(fid, k, j) for fid, v in data.items() for k in range(3) for j in range(len(v[k]))]
        with mp.get_context('fork').Pool(pool_n) as pool:
            fs = pool.map(feat, [data[fid][k][j] for fid, k, j in flat], chunksize=8)
        feats = {fid: ([], [], []) for fid in data}
        for (fid, k, j), f in zip(flat, fs):
            feats[fid][k].append(f)
        G['feats'] = feats
        with mp.get_context('fork').Pool(pool_n) as pool:
            res = pool.map(finger_job, [f for f in feats if feats[f][0] and feats[f][1]])
        gs = np.array([x for _, g, _ in res for x in g])
        im = np.array([x for _, _, i in res for x in i])
        thr = np.unique(np.concatenate([gs, im]))
        eer = min(max(np.mean(im >= t), np.mean(gs < t)) for t in thr)
        print(f'{s:18s} {len(res):4d} {scale:5.2f} | {np.median(gs):7.2f} {np.mean(gs < THR):7.1%} | '
              f'{im.max():7.2f} {np.mean(im >= THR):7.2%} | {eer:5.1%}   ({time.time() - t0:.0f}s)', flush=True)
        tot_g.append(gs)
        tot_i.append(im)
        tot_s += fs
    gs, im = np.concatenate(tot_g), np.concatenate(tot_i)
    print(f'{"ALL":18s} {"":4s} {"":5s} | {np.median(gs):7.2f} {np.mean(gs < THR):7.1%} | {im.max():7.2f} {np.mean(im >= THR):7.2%} |'
          f'   ({len(gs)} genuine, {len(im)} impostor comparisons)')
    if not args.no_stranger:
        t = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'templates', 'right-index.npz'))
        G['user'] = [matcher2.Feat(i) for i in t['images']]
        G['all'] = tot_s
        with mp.get_context('fork').Pool(pool_n) as pool:
            ss = np.array(pool.map(stranger_job, range(len(tot_s)), chunksize=8))
        print(f'STRANGERS vs your template: {len(ss)} patches, matched {(ss >= THR).sum()}, '
              f'max {ss.max():.2f}, >=0.45: {(ss >= 0.45).sum()}')


if __name__ == '__main__':
    main()
