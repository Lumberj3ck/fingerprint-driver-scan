#!/usr/bin/env python3
"""Userspace capture tool for the ELAN 04f3:0903 fingerprint reader (80x80 press sensor).

Protocol follows what ELAN's Windows driver 3.5.11001.11201 sends (see ../analysis/PROTOCOL.md):
init sequence, then per touch: 40 31 (arm), 40 3f (wait for finger -> 0x55), 00 09 (read frame).

Usage:
  python linux/elan0903.py info                       # init only: firmware version + background frame
  python linux/elan0903.py capture --label right-index --touches 10
Output goes to dataset/<label>/<timestamp>/ : raw frames, background, best frame PNGs, contact sheet.
"""
import argparse
import os
import struct
import sys
import time
from datetime import datetime

import usb.core
import usb.util

VID, PID = 0x04F3, 0x0903
EP_OUT, EP_IMG, EP_REPLY = 0x01, 0x82, 0x83
W = H = 80
FRAME_BYTES = W * H * 2


class Elan0903:
    def __init__(self):
        self.dev = usb.core.find(idVendor=VID, idProduct=PID)
        if self.dev is None:
            sys.exit('Reader 04f3:0903 not found (is the Windows VM still running?)')
        try:
            if self.dev.is_kernel_driver_active(0):
                self.dev.detach_kernel_driver(0)
        except (NotImplementedError, usb.core.USBError):
            pass
        try:
            self.dev.set_configuration()
        except usb.core.USBError as e:
            if e.errno == 13:
                sys.exit('Permission denied: install linux/70-elan-0903.rules (see README) and replug or re-trigger udev')
            raise
        usb.util.claim_interface(self.dev, 0)
        self.background = None

    def close(self):
        try:
            self.cmd(b'\x00\x0b')
        finally:
            usb.util.release_interface(self.dev, 0)
            usb.util.dispose_resources(self.dev)

    # --- low level -------------------------------------------------------
    def cmd(self, data, reply=0, timeout=1000):
        self.dev.write(EP_OUT, data, timeout=timeout)
        if reply:
            return bytes(self.dev.read(EP_REPLY, reply, timeout=timeout))
        return b''

    def frame(self):
        self.dev.write(EP_OUT, b'\x00\x09', timeout=1000)
        buf = bytes(self.dev.read(EP_IMG, FRAME_BYTES, timeout=2000))
        if len(buf) != FRAME_BYTES:
            raise IOError(f'short frame: {len(buf)} bytes')
        return list(struct.unpack(f'<{W * H}H', buf)), buf

    # --- protocol --------------------------------------------------------
    def init(self):
        """Same sequence the Windows driver sends at device start."""
        info = {}
        self.cmd(b'\x00\x0b')
        info['reg08'] = self.cmd(b'\x40\x21\x08', 1).hex()
        info['reg09'] = self.cmd(b'\x40\x21\x09', 1).hex()
        info['reg0a'] = self.cmd(b'\x40\x21\x0a', 1).hex()
        self.cmd(b'\x40\x21\x0a', 1)
        fw = self.cmd(b'\x40\x19', 2)
        info['fw'] = f'0x{fw[0]:02x}{fw[1]:02x}'
        info['2a'] = self.cmd(b'\x40\x2a', 2).hex()
        info['1c'] = self.cmd(b'\x40\x1c', 1).hex()
        info['46'] = self.cmd(b'\x40\x46', 1).hex()
        info['47'] = self.cmd(b'\x40\x47', 1).hex()
        self.background, self.background_raw = self.frame()
        info['24'] = self.cmd(b'\x40\x24', 2).hex()
        info['bg_mean'] = sum(self.background) // len(self.background)
        return info

    def wait_finger(self, timeout_s=15):
        """40 31 (arm) + 40 3f; the reader answers 0x55 once a finger touches."""
        self.cmd(b'\x40\x31')
        self.dev.write(EP_OUT, b'\x40\x3f', timeout=1000)
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                r = bytes(self.dev.read(EP_REPLY, 1, timeout=500))
            except usb.core.USBTimeoutError:
                continue
            return r == b'\x55', r
        return False, b''

    def contact(self, px):
        """Mean absolute difference from background: ~0 without finger, large with finger."""
        bg = self.background
        return sum(abs(a - b) for a, b in zip(px, bg)) / len(px)

    def wait_lift(self, threshold, timeout_s=10):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            px, _ = self.frame()
            if self.contact(px) < threshold:
                return True
            time.sleep(0.05)
        return False


def sharpness(px, bg):
    """Simple focus measure: mean squared horizontal+vertical gradient of the background-subtracted frame."""
    d = [a - b for a, b in zip(px, bg)]
    s = 0
    for y in range(H - 1):
        row = y * W
        for x in range(W - 1):
            i = row + x
            s += (d[i + 1] - d[i]) ** 2 + (d[i + W] - d[i]) ** 2
    return s / ((W - 1) * (H - 1))


def save_png(px, bg, path, scale=4):
    from PIL import Image
    d = [a - b for a, b in zip(px, bg)]
    srt = sorted(d)
    lo, hi = srt[len(d) // 50], srt[-len(d) // 50]
    span = max(hi - lo, 1)
    img = Image.new('L', (W, H))
    img.putdata([max(0, min(255, int(255 * (v - lo) / span))) for v in d])
    img.resize((W * scale, H * scale), Image.NEAREST).save(path)
    return img


def cmd_info(_args):
    r = Elan0903()
    try:
        info = r.init()
    finally:
        r.close()
    for k, v in info.items():
        print(f'{k:8s} {v}')


def cmd_capture(args):
    from PIL import Image
    out = os.path.join(args.out, args.label, datetime.now().strftime('%Y%m%d-%H%M%S'))
    os.makedirs(out, exist_ok=True)
    r = Elan0903()
    bests = []
    try:
        info = r.init()
        print(f"Reader ready: firmware {info['fw']}, background mean {info['bg_mean']}")
        with open(os.path.join(out, 'background.raw'), 'wb') as f:
            f.write(r.background_raw)
        # Contact threshold: frames with a finger differ from background by hundreds; without, by ~10.
        noise = r.contact(r.frame()[0])
        threshold = max(40.0, noise * 4)
        t = 0
        while t < args.touches:
            print(f'[{t + 1}/{args.touches}] Place your finger on the sensor...', flush=True)
            ok, rep = r.wait_finger()
            if not ok:
                print(f'   no finger detected (reply {rep.hex() or "none"}), trying again')
                continue
            frames = []
            for _ in range(args.frames):
                px, raw = r.frame()
                frames.append((px, raw, r.contact(px)))
            tdir = os.path.join(out, f'touch{t:02d}')
            os.makedirs(tdir, exist_ok=True)
            for i, (_, raw, _) in enumerate(frames):
                with open(os.path.join(tdir, f'frame{i:02d}.raw'), 'wb') as f:
                    f.write(raw)
            # best frame: among frames with clear contact, the sharpest one
            cand = [(sharpness(px, r.background), i) for i, (px, _, c) in enumerate(frames) if c > threshold]
            if not cand:
                print('   finger too light / no contact in frames, repeat this touch')
                continue
            s, bi = max(cand)
            img = save_png(frames[bi][0], r.background, os.path.join(tdir, 'best.png'))
            bests.append(img)
            contacts = ', '.join(f'{c:.0f}' for _, _, c in frames[:6])
            print(f'   captured {len(frames)} frames (contact {contacts} ...), best #{bi} sharpness {s:.0f}')
            print('   lift your finger', flush=True)
            if not r.wait_lift(threshold):
                print('   (finger still on the sensor? continuing)')
            t += 1
    finally:
        r.close()
    if bests:
        cols = min(5, len(bests))
        rows = (len(bests) + cols - 1) // cols
        sheet = Image.new('L', (cols * 244, rows * 244), 30)
        for i, im in enumerate(bests):
            sheet.paste(im.resize((240, 240), Image.NEAREST), ((i % cols) * 244 + 2, (i // cols) * 244 + 2))
        sheet.save(os.path.join(out, 'sheet.png'))
    print(f'Saved to {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('info', help='init reader and print firmware/info')
    c = sub.add_parser('capture', help='capture press images')
    c.add_argument('--label', required=True, help='e.g. right-index')
    c.add_argument('--touches', type=int, default=10)
    c.add_argument('--frames', type=int, default=20, help='frames to read per touch (Windows reads ~20)')
    c.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset'))
    args = ap.parse_args()
    {'info': cmd_info, 'capture': cmd_capture}[args.cmd](args)


if __name__ == '__main__':
    main()
