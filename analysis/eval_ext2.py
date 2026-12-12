#!/usr/bin/env python3
"""Tuning harness: external sets with DENSE enrollment (grid patches covering impressions 1-2), so failures
reflect matching, not coverage. Genuine probes: 3 random patches from each of impressions 5-8.
Impostors: 1 patch from 15 other fingers of the same set. Plus the user's own data (template vs own
touches / own other fingers / person2). Usage: eval_ext2.py [--fingers N] [--set-param mod.NAME=val ...]"""
import argparse, glob, os, time, multiprocessing as mp
import numpy as np, cv2
import extdata, fpdata, matcher, matcher2, eval_ext

G = {}


def grid(img, scale, stride=40):
    im = 255 - cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    fg = extdata.foreground_big(im)
    out = []
    for y in range(0, im.shape[0] - 80, stride):
        for x in range(0, im.shape[1] - 80, stride):
            if fg[y:y + 80, x:x + 80].mean() > 0.9:
                p = im[y:y + 80, x:x + 80].astype(np.float32)
                out.append((p - p.mean()) * 12 + 3000)
    return out


def job(args):
    kind, fid, i = args
    gal = G['gal'][fid]
    return kind, fid, matcher2.score(G['probe'][(kind, fid, i)], gal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fingers', type=int, default=8)
    ap.add_argument('--sets', default=','.join(extdata.SETS))
    ap.add_argument('--set-param', action='append', default=[])
    a = ap.parse_args()
    eval_ext.apply_params(a.set_param)
    rng = np.random.default_rng(0)
    gal, probe, jobs = {}, {}, []
    for s in a.sets.split(','):
        F = extdata.fingers(s)
        scale = 9.85 / np.nanmedian([extdata.ridge_period(im) for v in F.values() for im in v[:2]])
        ids = sorted(F)[:a.fingers]
        imp_patch = {}
        for fid in ids:
            key = f'{s}/{fid}'
            gal[key] = [x for im in F[fid][:2] for x in grid(im, scale)]
            for j, im in enumerate(F[fid][4:8]):
                for k, (p, _) in enumerate(extdata.patches(im, scale, 3, rng)):
                    probe[('gen', key, j * 3 + k)] = p
            ps = extdata.patches(F[fid][4 + rng.integers(0, 4)], scale, 1, rng)
            if ps:
                imp_patch[key] = ps[0][0]
        for fid in ids:
            key = f'{s}/{fid}'
            others = [o for o in imp_patch if o != key]
            for i, o in enumerate(others[:15]):
                probe[('imp', key, i)] = imp_patch[o]
    t0 = time.time()
    with mp.get_context('fork').Pool(11) as pool:
        keys = list(gal)
        gf = pool.map(lambda_feats, [gal[k] for k in keys])
        G['gal'] = dict(zip(keys, gf))
        pk = list(probe)
        pf = pool.map(matcher2.Feat, [probe[k] for k in pk], chunksize=16)
        G['probe'] = dict(zip(pk, pf))
    with mp.get_context('fork').Pool(11) as pool:
        res = pool.map(job, list(G['probe']), chunksize=4)
    gs = np.array([s for k, _, s in res if k == 'gen'])
    im = np.array([s for k, _, s in res if k == 'imp'])
    thr = np.unique(np.concatenate([gs, im]))
    eer = min(max(np.mean(im >= t), np.mean(gs < t)) for t in thr)
    frr_far0 = np.mean(gs <= im.max())
    print(f'EXTERNAL dense: genuine {len(gs)} median {np.median(gs):.2f}, FRR@.55 {np.mean(gs < .55):.1%} | impostor {len(im)} '
          f'max {im.max():.2f} FAR@.55 {np.mean(im >= .55):.2%} | EER {eer:.1%} | FRR@FAR0 {frr_far0:.1%} '
          f'| best thr ~{np.percentile(im, 100):.2f}  ({time.time() - t0:.0f}s)')
    # user's own data
    ok = lambda i: matcher.quality(i)[0] >= 0.35 and matcher.quality(i)[1] >= 200000
    t = np.load('../templates/right-index.npz')
    U = [matcher2.Feat(i) for i in t['images']]
    labels = sorted(os.path.basename(d) for d in glob.glob(os.path.join(fpdata.ROOT, '*')) if os.path.isdir(d))
    G['U'] = U
    gen = [i for l in labels if l.startswith('right-index') for n, i in fpdata.load_label(l) if ok(i) and '233410' not in n]
    imp = [i for l in labels if not l.startswith('right-index') for n, i in fpdata.load_label(l) if ok(i)]
    with mp.get_context('fork').Pool(11) as pool:
        ug = np.array(pool.map(user_score, gen))
        ui = np.array(pool.map(user_score, imp))
    print(f'OWN DATA      : genuine {len(ug)} min {ug.min():.2f} median {np.median(ug):.2f} | impostor {len(ui)} max {ui.max():.2f}')


def lambda_feats(imgs):
    return [matcher2.Feat(i) for i in imgs]


def user_score(img):
    return matcher2.score(matcher2.Feat(img), G['U'])


if __name__ == '__main__':
    main()
