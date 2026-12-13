# analysis/

Protocol notes and matcher research. Python 3, dependencies in `../requirements.txt` (the project uses a
`.venv` at the repository root). Most scripts read the own captures from `../dataset/` (not in the repository;
record with `linux/elan0903.py capture` or `linux/fpenroll.py`), and the external sets from `../external/raw/`.

## Protocol

| File | |
|---|---|
| `PROTOCOL.md` | USB protocol of the 04f3:0903 as observed from the vendor driver |
| `render_frames.py` | Render frames from a tshark dump of a usbmon capture into a contact sheet |

## Matchers

| File | |
|---|---|
| `fpdata.py` | Load captures (`dataset/<label>/<session>/touchNN/frameNN.raw`), background subtraction, best frame; honours `dataset/EXCLUDED.txt` |
| `matcher2.py` | **Current matcher** (Python reference of `driver/elan0903/e0903-match.c`) |
| `matcher.py` | Earlier SIFT + ECC alignment matcher; also foreground mask and quality measures used everywhere |
| `minutiae.py` | Orientation field, Gabor enhancement, minutiae extraction |
| `mosaic.py` | Places enrolled touches in a common frame (coverage map for `linux/fpenroll.py`; evidence scoring was dropped) |
| `extdata.py` | Public datasets turned into sensor-like 80x80 patches (ridge period, polarity, finger area matched) |

## Evaluations

| File | Question |
|---|---|
| `eval_libfprint.py` | How does stock libfprint (NBIS) do on these images? (via its virtual image driver) |
| `eval_matchers.py`, `eval_sift_variants.py` | SIFT/RANSAC and variants |
| `eval2.py`, `eval3.py` | `matcher.py`; mosaic scoring vs best single match |
| `eval4.py` | `matcher2.py` on own data: fixed enrollment (T) and random 15-touch enrollments (B) |
| `eval_ext.py`, `eval_ext2.py` | `matcher2.py` on external data (sparse / dense enrollment); `--set-param module.NAME=value` for tuning |
| `eval_both.py` | The driver's C matcher vs `matcher2.py` on identical splits |
| `validate_port.py` | C port vs Python, touch by touch (run after every matcher change) |

`eval_ext2.py --sets clean` is the tuning set; keep some sets (e.g. FVC2000/2004, L3-SF R3/R4) held out.
`neuro_crossmatch` and `neuro_uareu` contain the same people, so don't pair them as impostors.
