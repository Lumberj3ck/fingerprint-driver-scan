"""Render ELAN 04f3:0903 frames (80x80, uint16 LE) from a tshark TSV dump into a contact sheet.
Usage: python3 render_frames.py <bulk.tsv> <background.tsv> <out.png> [touch_index ...]
TSV columns: time, endpoint, urb_type, data_len, capdata (hex)."""
import sys
from PIL import Image
W = H = 80

def frames_by_touch(path):
    touches, cur = [], None
    for line in open(path):
        f = line.rstrip('\n').split('\t')
        if len(f) < 5:
            continue
        ep, typ, data = f[1], f[2].strip("'"), f[4]
        if ep == '0x01' and typ == 'S' and data.startswith('403f'):
            cur = []
            touches.append(cur)
        elif ep == '0x82' and typ == 'C' and len(data) == W * H * 4 and cur is not None:
            b = bytes.fromhex(data)
            cur.append([int.from_bytes(b[2*i:2*i+2], 'little') for i in range(W * H)])
    return touches

def background(path):
    for line in open(path):
        f = line.rstrip('\n').split('\t')
        if len(f) >= 5 and f[1] == '0x82' and len(f[4]) == W * H * 4:
            b = bytes.fromhex(f[4])
            return [int.from_bytes(b[2*i:2*i+2], 'little') for i in range(W * H)]

def to_img(px, bg):
    d = [p - q for p, q in zip(px, bg)]
    lo, hi = sorted(d)[len(d)//50], sorted(d)[-len(d)//50]
    span = max(hi - lo, 1)
    img = Image.new('L', (W, H))
    img.putdata([max(0, min(255, int(255 * (v - lo) / span))) for v in d])
    return img.resize((W * 3, H * 3), Image.NEAREST)

touches = frames_by_touch(sys.argv[1])
bg = background(sys.argv[2])
sel = [int(x) for x in sys.argv[4:]] or [0]
cols = 8
rows = []
for t in sel:
    fr = touches[t]
    picks = [fr[i] for i in range(0, len(fr), max(1, len(fr) // cols))][:cols]
    rows.append([to_img(p, bg) for p in picks])
sheet = Image.new('L', (cols * 246, len(rows) * 246), 40)
for r, row in enumerate(rows):
    for c, im in enumerate(row):
        sheet.paste(im, (c * 246 + 3, r * 246 + 3))
sheet.save(sys.argv[3])
print('touches:', len(touches), 'frames per touch:', [len(t) for t in touches])
