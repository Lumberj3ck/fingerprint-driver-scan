#!/usr/bin/env python3
"""Evaluate analysis/matcher.py.

Protocol A: gallery = right-index-enroll (as recorded), probes = right-index-verify + right-index.
Protocol B: gallery = random 15 of all 40 right-index touches (models an enrollment that covers the
            finger well, like Windows' 80% coverage rule), probes = the other 25; averaged over splits.
Impostors (both): left-index, right-middle, right-thumb, left-middle.
Probes failing the quality gate count as "retry" (not as reject), and are reported separately.
"""
import argparse

import numpy as np

import fpdata
import matcher

IMPOSTOR_LABELS = ('left-index', 'right-middle', 'right-thumb', 'left-middle')


def metrics(gs, im):
    gs, im = np.asarray(gs, float), np.asarray(im, float)
    thr = np.unique(np.concatenate([gs, im, [np.inf]]))
    eer = min(max(np.mean(im >= t), np.mean(gs < t)) for t in thr)
    frr0 = np.mean(gs <= im.max())
    t1 = np.sort(im)[-max(1, len(im) // 100)]          # ~1% FAR on this tiny set = all but the top impostor
    frr1 = np.mean(gs < t1) if len(im) >= 50 else np.nan
    return eer, frr0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--min-fg', type=float, default=0.35, help='quality gate: min finger-area fraction')
    ap.add_argument('--min-sharp', type=float, default=200000, help='quality gate: min sharpness')
    ap.add_argument('--splits', type=int, default=20)
    args = ap.parse_args()

    def load(labels):
        out = []
        for l in labels:
            for n, img in fpdata.load_label(l):
                fg, sh = matcher.quality(img)
                out.append((n, matcher.Feat(img), fg >= args.min_fg and sh >= args.min_sharp))
        return out

    enroll = load(['right-index-enroll'])
    verify = load(['right-index-verify', 'right-index'])
    imp = load(IMPOSTOR_LABELS)
    gate = lambda xs: [x for x in xs if x[2]]
    print(f'quality gate (fg>={args.min_fg}, sharp>={args.min_sharp:.0f}): retry rate '
          f'genuine {1 - len(gate(enroll + verify)) / len(enroll + verify):.0%}, '
          f'impostor {1 - len(gate(imp)) / len(imp):.0%}')

    keys = ('inl', 'score', 'mp', 'comb')

    def run(gal, gen, im):
        gf = [f for _, f, _ in gal]
        out = {}
        for k in keys:
            gs = [matcher.match(f, gf, k)[0] for _, f, _ in gen]
            ims = [matcher.match(f, gf, k)[0] for _, f, _ in im]
            out[k] = metrics(gs, ims) + (np.median(gs), max(ims))
        return out

    # Protocol A: enrollment as recorded (gallery gated too, like an enroll that rejects bad touches)
    ra = run(gate(enroll), gate(verify), gate(imp))
    print('\nProtocol A (recorded enrollment, one side of the finger)')
    for k in keys:
        eer, frr0, gm, imax = ra[k]
        print(f'  {k:6s} EER {eer:5.1%}   FRR@FAR0 {frr0:5.1%}   (genuine median {gm:.1f}, best impostor {imax:.1f})')

    # Protocol B: random well-spread enrollment
    rng = np.random.default_rng(0)
    allg = gate(enroll + verify)
    acc = {k: [] for k in keys}
    for _ in range(args.splits):
        idx = rng.permutation(len(allg))
        gal = [allg[i] for i in idx[:15]]
        gen = [allg[i] for i in idx[15:]]
        r = run(gal, gen, gate(imp))
        for k in keys:
            acc[k].append(r[k][:2])
    print(f'\nProtocol B (random 15 of {len(allg)} right-index touches as enrollment, {args.splits} splits)')
    for k in keys:
        a = np.array(acc[k])
        print(f'  {k:6s} EER {a[:, 0].mean():5.1%}   FRR@FAR0 {a[:, 1].mean():5.1%}  (worst split {a[:, 1].max():.0%})')


if __name__ == '__main__':
    main()
