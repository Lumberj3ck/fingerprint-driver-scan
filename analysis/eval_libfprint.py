#!/usr/bin/env python3
"""Baseline: run our 80x80 press images through the *installed* libfprint (NBIS mindtct + bozorth3)
via its virtual_image test driver, exactly like libfprint's own tests/virtual-image.py does.

libfprint only reports match / no match (virtual_image uses the default bozorth3 threshold 40;
the real elan driver uses 24). Enrollment takes 5 stages, fed from the right-index-enroll set.
Usage: eval_libfprint.py [--scale 1|2] [--invert]
"""
import argparse
import os
import socket
import struct
import tempfile

import cv2
import gi
import numpy as np

gi.require_version('FPrint', '2.0')
from gi.repository import FPrint, GLib  # noqa: E402

import fpdata  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--scale', type=int, default=1)
ap.add_argument('--invert', action='store_true', help='make ridges dark (NBIS convention)')
args = ap.parse_args()

tmp = tempfile.mkdtemp(prefix='fpvirt-')
sock_path = os.path.join(tmp, 'virtual-image.socket')
os.environ['FP_VIRTUAL_IMAGE'] = sock_path
os.environ['FP_VIRTUAL_IMAGE_HOT_SECONDS'] = '-1'  # disable simulated overheating (as libfprint's tests do)
ctx = GLib.main_context_default()
fctx = FPrint.Context()
dev = next(d for d in fctx.get_devices() if d.get_driver() == 'virtual_image')
dev.open_sync()
con = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
con.connect(sock_path)


def prep(img):
    u8 = fpdata.to_u8(img)
    if args.invert:
        u8 = 255 - u8
    if args.scale != 1:
        u8 = cv2.resize(u8, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_CUBIC)
    return u8


def send(u8):
    h, w = u8.shape
    con.sendall(struct.pack('ii', w, h) + u8.tobytes())


def wait_needed(timeout_ms=5000):
    done = [False]
    src = GLib.timeout_add(timeout_ms, lambda: done.__setitem__(0, True) or False)
    while not done[0]:
        if dev.get_finger_status() & FPrint.FingerStatusFlags.NEEDED:
            GLib.source_remove(src)
            return True
        ctx.iteration(True)
    return False


def enroll(images):
    state = {'stage': 0, 'retries': 0, 'print': None, 'err': None}

    def progress(d, stage, p, err, *user):
        if err:
            state['retries'] += 1
        state['stage'] = stage

    def done(d, res):
        try:
            state['print'] = d.enroll_finish(res)
        except GLib.Error as e:
            state['err'] = e

    tmpl = FPrint.Print.new(dev)
    tmpl.props.finger = FPrint.Finger.RIGHT_INDEX
    dev.enroll(tmpl, None, progress, tuple(), done)
    used = 0
    for _, img in images:
        if state['print'] or state['err']:
            break
        if not wait_needed():
            break
        before = (state['stage'], state['retries'])
        send(prep(img))
        used += 1
        while (state['stage'], state['retries']) == before and not state['print'] and not state['err']:
            ctx.iteration(True)
    while state['print'] is None and state['err'] is None:
        ctx.iteration(True)
    return state, used


def verify(tmpl, img):
    r = {}

    def done(d, res):
        try:
            r['match'], _ = d.verify_finish(res)
        except GLib.Error as e:
            r['error'] = e.message

    dev.verify(tmpl, callback=done)
    wait_needed()
    send(prep(img))
    while not r:
        ctx.iteration(True)
    return r


gallery = fpdata.load_label('right-index-enroll')
genuine = fpdata.load_label('right-index-verify') + fpdata.load_label('right-index')
impostor = sum((fpdata.load_label(l) for l in ('left-index', 'right-middle', 'right-thumb', 'left-middle')), [])

st, used = enroll(gallery)
if st['err']:
    raise SystemExit(f'enroll failed: {st["err"].message}')
print(f'scale {args.scale} invert {args.invert}: enrolled after {used} images ({st["retries"]} rejected as retry)')

def run(probes):
    acc = rej = retry = 0
    for _, img in probes:
        r = verify(st['print'], img)
        if 'error' in r:
            retry += 1
        elif r['match']:
            acc += 1
        else:
            rej += 1
    return acc, rej, retry

ga, gr, gt = run(genuine)
ia, ir, it = run(impostor)
n_g, n_i = len(genuine), len(impostor)
print(f'  genuine : {ga}/{n_g} accepted, {gr} rejected, {gt} retry/error  -> FRR {(gr + gt) / n_g:.0%}')
print(f'  impostor: {ia}/{n_i} accepted, {ir} rejected, {it} retry/error  -> FAR {ia / n_i:.0%}')
dev.close_sync()
