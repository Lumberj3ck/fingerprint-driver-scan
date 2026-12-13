# ELAN 04f3:0903 fingerprint reader on Linux

A working Linux driver for the ELAN **04f3:0903** fingerprint reader (found in e.g. the ASUS VivoBook 16
M1603QA), plus the research behind it.

Stock libfprint drives this reader with its generic `elan` driver: swipe-mode capture and NBIS minutiae
matching. On this sensor's tiny 80x80 press images that accepts essentially none of the genuine touches. This
project:

1. recorded what ELAN's own Windows driver does on the USB bus (Windows 11 in a KVM guest, `usbmon` on the
   host),
2. reimplemented the capture protocol on Linux,
3. built a matcher that works on 4x4 mm partial prints, tested on own and public data,
4. ships it as a libfprint driver, so **fprintd, `sudo`, login and the lock screen** can use the reader.

## Status

| | |
|---|---|
| Driver | `elan0903`: full libfprint `FpDevice` with press capture and host-side matching. In daily use via fprintd + PAM |
| Enrollment | 12 touches; touches that duplicate an already enrolled area are asked again |
| Verify | ~0.2-0.5 s after the touch |
| Own data (68 genuine / 123 other-finger touches) | 67/68 accepted, 0/123 accepted, threshold 0.55 |
| External data (7 sets, 888 genuine / 882 stranger patches) | EER 4.1 %, 0 strangers accepted at 0.55 |

Tested only with this one reader (firmware 0x0170) and essentially one user's finger, so treat it as a working
prototype, not a certified biometric product.

## Quick start (Arch-based distros)

```sh
cd packaging/libfprint-elan0903
makepkg -d                                   # builds upstream libfprint + driver/
sudo pacman -U libfprint-elan0903-*.pkg.tar.zst   # replaces the libfprint package
fprintd-enroll -f right-index-finger         # 12 touches, vary the position
fprintd-verify -f right-index-finger
```

To get stock libfprint back: `sudo pacman -S libfprint`. Other distributions: see [driver/README.md](driver/README.md)
for building libfprint with the driver by hand.

Prints enrolled with the stock `elan` driver don't carry over; delete them (`fprintd-delete $USER`) and enroll
again.

## Repository layout

| Path | What |
|---|---|
| [`driver/`](driver/) | **The libfprint driver**: `elan0903.c` (USB + libfprint glue), `e0903-match.c/.h` (matcher, plain C), integration patch |
| [`packaging/`](packaging/) | Arch `PKGBUILD`: pinned upstream libfprint + `driver/` |
| [`analysis/PROTOCOL.md`](analysis/PROTOCOL.md) | The USB protocol: endpoints, init sequence, per-touch flow, frame format |
| [`analysis/`](analysis/) | Matcher research in Python and evaluation harnesses, see [analysis/README.md](analysis/README.md) |
| [`linux/`](linux/) | Userspace tools: capture (`elan0903.py`), enroll/verify prototype (`fpenroll.py`), udev rule |
| [`ctest/`](ctest/) | Builds the driver's matcher standalone (CLI + shared library for Python) |
| [`vm/`](vm/) | Windows 11 KVM guest with USB passthrough and `usbmon` capture, used to observe the vendor driver |
| [`windows-driver/`](windows-driver/) | Notes on patching the vendor driver to run inside the VM (no vendor binaries) |
| [`windows-logs/`](windows-logs/) | Logs of the vendor driver failing in the VM (Code 31, power policy) |
| `external/zips/SHA256SUMS` | Checksums of the public datasets used for tuning (FVC2000/2002/2004 B, Neurotechnology samples) |

## How it works

**Sensor.** 80x80 pixels, 16-bit, ~500 dpi, so about 4x4 mm of skin (ridge period ~9.85 px). Press type: the
finger rests on it, no swiping. A touch is captured as ~20 frames; the driver subtracts a background frame
taken at init and keeps the sharpest frame with full contact.

**Matching.** An 80x80 patch holds only a handful of minutiae, so minutiae matchers (NBIS/bozorth3) fail.
The matcher compares fine detail instead (pores, ridge edges):

1. local contrast normalisation and a finger mask,
2. ridge orientation, then two "residual" images: the image minus an oriented Gabor reconstruction of its
   ridges (period 6.5 px), and the image minus a locally fitted ridge carrier (period 9.5 px). Both remove the
   plain parallel ridges that any two fingers share and keep what is individual,
3. alignment: masked FFT cross-correlation at half resolution over 13 rotations (-36..+36 deg), then sub-pixel
   ECC refinement (affine, Euclidean fallback when the fit stretches > 8 %),
4. score = sqrt(corr(residual 1) x corr(residual 2)) over the shared area, gated on ridge correlation >= 0.5 and
   >= 1500 px overlap. A probe's score is its best match over the enrolled touches; accept at >= 0.55.

Templates store the raw enrolled images (int16); features are recomputed at each verify, so matcher improvements
don't invalidate enrolled fingers.

## Research path, briefly

- **Windows driver.** The current ELAN driver (3.11) is match-on-chip only and hangs on this firmware. The older
  image-based driver 3.5.11001.11201 works and does host-side matching. In the VM it needed a patch to ignore a
  power-policy call the virtual USB controller can't honour. The protocol was derived from its USB traffic
  (`analysis/PROTOCOL.md`); no vendor code is included or copied.
- **Matchers tried** (see `analysis/`): libfprint NBIS (0 % genuine accepted), SIFT+RANSAC, minutiae,
  mosaic/evidence summing (false matches on parallel ridges), block-wise matching (raised impostor scores).
  Fine-detail residual correlation won.
- **Data.** Own captures (right index, other fingers, a second person) are not in this repository. Public
  datasets were cut into sensor-like 80x80 patches (`analysis/extdata.py`) for tuning and held-out testing.
- **C port.** `analysis/validate_port.py` checks the C matcher against the Python reference touch by touch:
  identical scores on all 191 own touches.

## Privacy

Fingerprint captures, templates and rendered fingerprint images are excluded by `.gitignore` and are not in the
history. Keep it that way if you contribute: don't commit `dataset/`, `templates/`, `captures/` or images.

## License

MIT (see [LICENSE](LICENSE)), except the driver in `driver/`, which is LGPL-2.1-or-later like libfprint ([driver/LICENSE](driver/LICENSE)),
which it is built into.
