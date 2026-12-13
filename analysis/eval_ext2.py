#!/usr/bin/env python3
"""Tuning harness: external sets with DENSE enrollment (grid patches covering impressions 1-2), so failures
reflect matching, not coverage. Genuine probes: 3 random patches from each of impressions 5-8.
Impostors: 1 patch from 15 other fingers of the same set. Plus the user's own data (template vs own
touches / own other fingers / person2). Usage: eval_ext2.py [--fingers N] [--set-param mod.NAME=val ...]"""
import argparse, glob, os, time, multiprocessing as mp
import numpy as np, cv2
import extdata, fpdata, matcher, matcher2, eval_ext

G = {}


def crop_center(im, fg, max_sz=220):
    """Crop around the finger foreground centroid to at most max_sz x max_sz (realistic enrollment area)."""
    ys, xs = np.nonzero(fg)
    if len(ys) == 0:
        return im, fg
    cy, cx = int(np.median(ys)), int(np.median(xs))
    H, W = im.shape
    h = min(H, max_sz)
    w = min(W, max_sz)
    y0 = int(np.clip(cy - h // 2, 0, H - h))
    x0 = int(np.clip(cx - w // 2, 0, W - w))
    return im[y0:y0 + h, x0:x0 + w], fg[y0:y0 + h, x0:x0 + w]


def grid(img, scale, stride=40, max_sz=220):
    im = 255 - cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    fg = extdata.foreground_big(im)
    im, fg = crop_center(im, fg, max_sz=max_sz)
    H, W = im.shape
    ys = list(range(0, max(1, H - 80), stride))
    xs = list(range(0, max(1, W - 80), stride))
    if H >= 80 and (not ys or ys[-1] != H - 80):
        ys.append(H - 80)
    if W >= 80 and (not xs or xs[-1] != W - 80):
        xs.append(W - 80)
    out = []
    for y in ys:
        for x in xs:
            if y + 80 <= H and x + 80 <= W and fg[y:y + 80, x:x + 80].mean() > 0.9:
                p = im[y:y + 80, x:x + 80].astype(np.float32)
                out.append((p - p.mean()) * 12 + 3000)
    return out


def center_patches(img, scale, n, rng, max_sz=200):
    im = 255 - cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    fg = extdata.foreground_big(im)
    im, fg = crop_center(im, fg, max_sz=max_sz)
    integ = cv2.integral(fg.astype(np.float32))
    H, W = im.shape
    cand = []
    for y in range(0, H - 80 + 1, 4):
        for x in range(0, W - 80 + 1, 4):
            s = integ[y + 80, x + 80] - integ[y, x + 80] - integ[y + 80, x] + integ[y, x]
            if s >= 0.95 * 6400:
                cand.append((y, x))
    if not cand:
        return []
    pick = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
    out = []
    for i in pick:
        y, x = cand[i]
        p = im[y:y + 80, x:x + 80].astype(np.float32)
        out.append((p - p.mean()) * 12 + 3000)
    return out


def job(args):
    kind, fid, i = args
    gal = G['gal'][fid]
    return kind, fid, matcher2.score(G['probe'][(kind, fid, i)], gal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fingers', type=int, default=12)
    ap.add_argument('--sets', default='clean', help='clean | new | legacy | all | comma-separated names')
    ap.add_argument('--set-param', action='append', default=[])
    ap.add_argument('--no-own', action='store_true')
    a = ap.parse_args()
    eval_ext.apply_params(a.set_param)
    presets = {
        'clean': extdata.CLEAN_SETS,
        'new': extdata.NEW_SETS,
        'legacy': extdata.SETS,
        'all': extdata.SETS + extdata.NEW_SETS,
    }
    set_list = presets[a.sets] if a.sets in presets else a.sets.split(',')
    rng = np.random.default_rng(0)
    gal, probe = {}, {}
    set_of = {}
    for s in set_list:
        F = extdata.fingers(s)
        scale = 9.85 / np.nanmedian([extdata.ridge_period(im) for v in list(F.values())[:25] for im in v[:2]])
        ids = sorted(F)[:a.fingers]
        imp_patch = {}
        for fid in ids:
            imps = F[fid]
            if len(imps) < 2:
                continue
            key = f'{s}/{fid}'
            set_of[key] = s
            if len(imps) >= 10:          # e.g. L3-SF: session 1 ([:5]) vs session 2 ([5:])
                gal_imps, prb_imps = imps[:2], imps[5:9]
            elif len(imps) >= 6:         # FVC / Neuro / FVS (8 imps)
                gal_imps, prb_imps = imps[:2], imps[4:8]
            else:                        # pairsets like MINEX III (2 imps)
                gal_imps, prb_imps = imps[:1], imps[1:]
            gal[key] = [x for im in gal_imps for x in grid(im, scale, stride=36 if min(im.shape) * scale < 200 else 44)]
            if not gal[key]:
                continue
            n_per_imp = 4 if len(prb_imps) == 1 else 3
            idx_g = 0
            for im in prb_imps:
                for p in center_patches(im, scale, n_per_imp, rng):
                    probe[('gen', key, idx_g)] = p
                    idx_g += 1
            ps = center_patches(prb_imps[int(rng.integers(0, len(prb_imps)))], scale, 1, rng)
            if ps:
                imp_patch[key] = ps[0]
        for fid in ids:
            key = f'{s}/{fid}'
            if key not in gal or not gal[key]:
                continue
            others = [o for o in imp_patch if o != key]
            for i, o in enumerate(others[:15]):
                probe[('imp', key, i)] = imp_patch[o]
    t0 = time.time()
    pool_n = max(1, (os.cpu_count() or 4) - 1)
    with mp.get_context('fork').Pool(pool_n) as pool:
        keys = list(gal)
        gf = pool.map(lambda_feats, [gal[k] for k in keys])
        G['gal'] = dict(zip(keys, gf))
        pk = list(probe)
        pf = pool.map(matcher2.Feat, [probe[k] for k in pk], chunksize=16)
        G['probe'] = dict(zip(pk, pf))
    with mp.get_context('fork').Pool(pool_n) as pool:
        res = pool.map(job, list(G['probe']), chunksize=4)
    print(f'{"set":18s} {"gen":>4s} {"imp":>4s} | {"g_med":>6s} {"FRR@.55":>7s} | {"i_max":>6s} {"FAR@.55":>7s} | {"EER":>5s} {"FRR@0":>6s}')
    for s in set_list:
        gs = np.array([sc for k, fid, sc in res if k == 'gen' and set_of[fid] == s])
        im = np.array([sc for k, fid, sc in res if k == 'imp' and set_of[fid] == s])
        if len(gs) == 0 or len(im) == 0:
            continue
        thr = np.unique(np.concatenate([gs, im]))
        eer = min(max(np.mean(im >= t), np.mean(gs < t)) for t in thr)
        frr0 = np.mean(gs <= im.max())
        print(f'{s:18s} {len(gs):4d} {len(im):4d} | {np.median(gs):6.3f} {np.mean(gs < .55):7.1%} | '
              f'{im.max():6.3f} {np.mean(im >= .55):7.2%} | {eer:5.1%} {frr0:6.1%}')
    gs = np.array([sc for k, _, sc in res if k == 'gen'])
    im = np.array([sc for k, _, sc in res if k == 'imp'])
    thr = np.unique(np.concatenate([gs, im]))
    eer = min(max(np.mean(im >= t), np.mean(gs < t)) for t in thr)
    frr_far0 = np.mean(gs <= im.max())
    print(f'{"EXTERNAL dense":18s} {len(gs):4d} {len(im):4d} | {np.median(gs):6.3f} {np.mean(gs < .55):7.1%} | '
          f'{im.max():6.3f} {np.mean(im >= .55):7.2%} | {eer:5.1%} {frr_far0:6.1%}  ({time.time() - t0:.0f}s)')
    if not a.no_own:
        # user's own data
        ok = lambda i: matcher.quality(i)[0] >= 0.35 and matcher.quality(i)[1] >= 200000
        tpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'templates', 'right-index.npz')
        t = np.load(tpath)
        U = [matcher2.Feat(i) for i in t['images']]
        labels = sorted(os.path.basename(d) for d in glob.glob(os.path.join(fpdata.ROOT, '*')) if os.path.isdir(d))
        G['U'] = U
        gen = [i for l in labels if l.startswith('right-index') for n, i in fpdata.load_label(l) if ok(i) and '233410' not in n]
        imp = [i for l in labels if not l.startswith('right-index') for n, i in fpdata.load_label(l) if ok(i)]
        with mp.get_context('fork').Pool(pool_n) as pool:
            ug = np.array(pool.map(user_score, gen))
            ui = np.array(pool.map(user_score, imp))
        thr_u = np.unique(np.concatenate([ug, ui]))
        eer_u = min(max(np.mean(ui >= t), np.mean(ug < t)) for t in thr_u)
        print(f'OWN DATA      : genuine {len(ug)} min {ug.min():.3f} p05 {np.percentile(ug, 5):.3f} med {np.median(ug):.3f} | '
              f'impostor {len(ui)} max {ui.max():.3f} top3 {np.round(np.sort(ui)[-3:], 3)} | EER {eer_u:.1%} FRR@0 {np.mean(ug <= ui.max()):.1%}')


def lambda_feats(imgs):
    return [matcher2.Feat(i) for i in imgs]


def user_score(img):
    return matcher2.score(matcher2.Feat(img), G['U'])


if __name__ == '__main__':
    main()
