#!/usr/bin/env python3
"""Coverage-guided enrollment + live verification prototype for the ELAN 04f3:0903.

  python linux/fpenroll.py enroll            # build templates/right-index.npz, shows coverage map live
  python linux/fpenroll.py verify            # live accept/reject per touch (saves touches to dataset/)
  python linux/fpenroll.py verify --label other-finger-live   # test with a wrong finger

Matcher: analysis/matcher.py + analysis/mosaic.py (masked SIFT alignment, ridge-correlation check,
consistency across the stitched enrollment map). Threshold is calibrated against the wrong-finger
touches in dataset/ (every label not starting with the enrolled finger's name).
"""
import argparse
import glob
import os
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
import fpdata    # noqa: E402
import matcher   # noqa: E402
import matcher2  # noqa: E402
import mosaic    # noqa: E402
from elan0903 import Elan0903  # noqa: E402

TEMPLATES = os.path.join(ROOT, 'templates')
MIN_FG, MIN_SHARP = 0.35, 200000
TARGET_AREA = 2.0      # covered area of the largest stitched piece, in sensor areas (80x80)
MIN_TOUCHES, MAX_TOUCHES = 12, 20  # matcher2: 12 well-spread touches gave 0/58 genuine rejects
F_THRESHOLD = 0.55   # matcher2 fine-detail correlation; genuine ~0.6-0.85, different fingers <= ~0.48 so far


# ------------------------------------------------------------------ capture
class Recorder:
    """Stores every touch in the dataset layout so it can be re-evaluated later."""

    def __init__(self, label, bg_raw):
        self.dir = os.path.join(fpdata.ROOT, label, datetime.now().strftime('%Y%m%d-%H%M%S'))
        os.makedirs(self.dir)
        with open(os.path.join(self.dir, 'background.raw'), 'wb') as f:
            f.write(bg_raw)
        self.n = 0

    def save(self, raws):
        d = os.path.join(self.dir, f'touch{self.n:02d}')
        os.makedirs(d)
        for i, raw in enumerate(raws):
            with open(os.path.join(d, f'frame{i:02d}.raw'), 'wb') as f:
                f.write(raw)
        self.n += 1


def open_reader():
    r = Elan0903()
    info = r.init()
    noise = r.contact(r.frame()[0])
    r.lift_threshold = max(40.0, noise * 4)
    print(f"Reader ready (firmware {info['fw']})")
    return r


def grab(r, rec, n_frames=20):
    """Wait for a finger, read frames, wait for lift. Returns (image or None, reason)."""
    while True:
        ok, _ = r.wait_finger(timeout_s=30)
        if ok:
            break
    raws = [r.frame()[1] for _ in range(n_frames)]
    print('   lift your finger', flush=True)
    rec.save(raws)
    bg = np.frombuffer(r.background_raw, '<u2').astype(np.float32).reshape(80, 80)
    best, bs = None, -1.0
    for raw in raws:
        d = np.frombuffer(raw, '<u2').astype(np.float32).reshape(80, 80) - bg
        if np.mean(np.abs(d)) < 200:
            continue
        s = fpdata.sharpness(d)
        if s > bs:
            best, bs = d, s
    r.wait_lift(r.lift_threshold)
    if best is None:
        return None, 'no clear contact'
    fg, sh = matcher.quality(best)
    if fg < MIN_FG:
        return None, f'only {fg:.0%} of the sensor covered - press flatter'
    if sh < MIN_SHARP:
        return None, 'light or blurry touch - press a bit firmer'
    return best, ''


# ------------------------------------------------------------------ coverage map
def ascii_map(cov, last=None, cw=6, ch=12):
    H, W = cov.shape
    rows = []
    for y in range(0, H, ch):
        line = ''
        for x in range(0, W, cw):
            c = cov[y:y + ch, x:x + cw].mean()
            l = last[y:y + ch, x:x + cw].mean() if last is not None else 0
            line += '@' if l > 0.5 else '#' if c > 0.6 else '+' if c > 0.1 else ' '
        rows.append('   |' + line + '|')
    border = '   +' + '-' * (len(rows[0]) - 5) + '+'
    return '\n'.join([border] + rows + [border])


def weakest_side(cov):
    ys, xs = np.nonzero(cov)
    cx, cy = xs.mean(), ys.mean()
    ext = {'left': cx - np.percentile(xs, 3), 'right': np.percentile(xs, 97) - cx,
           'top': cy - np.percentile(ys, 3), 'bottom': np.percentile(ys, 97) - cy}
    return min(ext, key=ext.get)


def last_mask(mo, feats, k):
    import cv2
    idx, T, (W, H), _ = mosaic.layout(mo, feats)
    if k not in idx:
        return None
    A = T[idx.index(k)]
    return cv2.warpAffine(feats[k].mask.astype(np.uint8), A, (W, H), flags=cv2.INTER_NEAREST).astype(bool)


# ------------------------------------------------------------------ enroll / verify
def impostor_images(finger):
    out = []
    for d in sorted(glob.glob(os.path.join(fpdata.ROOT, '*'))):
        if not os.path.isdir(d):
            continue
        label = os.path.basename(d)
        if not label.startswith(finger):
            out += [img for _, img in fpdata.load_label(label)]
    return [img for img in out if matcher.quality(img)[0] >= MIN_FG and matcher.quality(img)[1] >= MIN_SHARP]


def cmd_enroll(args):
    r = open_reader()
    rec = Recorder(f'{args.finger}-enroll', r.background_raw)
    imgs, feats, area = [], [], 0.0
    print(f'Enrolling {args.finger}. Touch the sensor repeatedly, each time with a slightly different part')
    print(f'of the finger (centre, left/right edges, tip, lower part). Goal: map area {TARGET_AREA:.0f} sensor areas.\n')
    try:
        while len(imgs) < MAX_TOUCHES:
            print(f'[{len(imgs) + 1}] place your finger...', flush=True)
            img, why = grab(r, rec)
            if img is None:
                print(f'   retry: {why}')
                continue
            imgs.append(img)
            feats.append(matcher2.Feat(img))
            mo = mosaic.Mosaic(feats)
            idx, _, _, cov = mosaic.layout(mo, feats)
            new_area = cov.sum() / 6400
            k = len(feats) - 1
            print(ascii_map(cov, last_mask(mo, feats, k)))
            if k not in idx:
                print('   this touch did not overlap the map - next time place it partly over a covered area')
            else:
                print(f'   map area {new_area:.1f}/{TARGET_AREA:.0f} sensor areas (+{new_area - area:.1f}),'
                      f' {len(idx)}/{len(feats)} touches connected')
            area = new_area
            if area >= TARGET_AREA and len(imgs) >= MIN_TOUCHES:
                break
            if len(imgs) >= 3:
                print(f'   suggestion: cover more of the {weakest_side(cov).upper()} side of the map'
                      ' (@ = where the last touch landed)')
    finally:
        r.close()

    print('\nChecking the template against the wrong-finger touches in dataset/ ...')
    mo = mosaic.Mosaic(feats)
    imp = impostor_images(args.finger)
    imp_scores = [matcher2.score(matcher2.Feat(i), feats) for i in imp]
    thr = F_THRESHOLD
    os.makedirs(TEMPLATES, exist_ok=True)
    path = os.path.join(TEMPLATES, f'{args.finger}.npz')
    np.savez_compressed(path, images=np.stack(imgs), threshold=thr, created=time.time())
    mosaic.render(mo, feats, os.path.join(TEMPLATES, f'{args.finger}-map.png'))
    worst = max(imp_scores, default=0)
    print(f'  {len(imp)} wrong-finger touches, best score {worst:.2f} (threshold {thr:.2f})'
          + ('  WARNING: above threshold' if worst >= thr else ''))

    # how would the earlier recorded verify touches do against this template?
    old = [img for l in (f'{args.finger}-verify', args.finger) for _, img in fpdata.load_label(l)]
    old = [i for i in old if matcher.quality(i)[0] >= MIN_FG and matcher.quality(i)[1] >= MIN_SHARP]
    if old:
        acc = sum(matcher2.score(matcher2.Feat(i), feats) >= thr for i in old)
        print(f'  earlier recorded touches of this finger: {acc}/{len(old)} accepted')
    print(f'Saved {path} ({len(imgs)} touches) and {args.finger}-map.png')


def cmd_verify(args):
    path = os.path.join(TEMPLATES, f'{args.finger}.npz')
    t = np.load(path)
    feats = [matcher2.Feat(i) for i in t['images']]
    thr = F_THRESHOLD
    r = open_reader()
    rec = Recorder(args.label or f'{args.finger}-live', r.background_raw)
    acc = rej = 0
    try:
        for n in range(args.touches):
            print(f'[{n + 1}/{args.touches}] place your finger...', flush=True)
            img, why = grab(r, rec)
            if img is None:
                print(f'   RETRY  ({why})')
                continue
            t0 = time.time()
            s = matcher2.score(matcher2.Feat(img), feats)
            dt = (time.time() - t0) * 1000
            if s >= thr:
                acc += 1
                print(f'   MATCH     score {s:.2f} / threshold {thr:.2f}   ({dt:.0f} ms)')
            else:
                rej += 1
                print(f'   NO MATCH  score {s:.2f} / threshold {thr:.2f}   ({dt:.0f} ms)')
    finally:
        r.close()
    print(f'\n{acc} matched, {rej} not matched, {args.touches - acc - rej} retries. Touches saved in {rec.dir}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--finger', default='right-index')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('enroll')
    v = sub.add_parser('verify')
    v.add_argument('--touches', type=int, default=10)
    v.add_argument('--label', help='dataset label to save touches under (default <finger>-live)')
    args = ap.parse_args()
    {'enroll': cmd_enroll, 'verify': cmd_verify}[args.cmd](args)


if __name__ == '__main__':
    main()
