# elan0903: libfprint driver for the ELAN 04f3:0903

| File | |
|---|---|
| `elan0903/elan0903.c` | `FpDevice` subclass: USB state machines (init, wait for finger, frames, wait for lift), enroll / verify / identify |
| `elan0903/e0903-match.c`, `.h` | The matcher: plain C (libm only), so it also builds outside libfprint (`make -C ctest`) |
| `libfprint-integration.patch` | Registers the driver in libfprint's meson files and removes 0903 from the stock `elan` driver |

Developed against upstream libfprint commit `e7d5dff` (1.94.100+).

## Build libfprint with the driver

```sh
git clone https://gitlab.freedesktop.org/libfprint/libfprint.git && cd libfprint
git checkout e7d5dff00aec813df43ed8d13dcd5b5e6ee1ca9b
cp -r /path/to/this/repo/driver/elan0903 libfprint/drivers/
patch -p1 < /path/to/this/repo/driver/libfprint-integration.patch
meson setup build -Dintrospection=false -Ddoc=false -Dgtk-examples=false
ninja -C build
```

Needs glib2 development tools (`glib-mkenums`; on Arch the `glib2-devel` package), gusb, gudev, pixman and
openssl headers. During development `libfprint/drivers/elan0903` can be a symlink to `driver/elan0903` here,
so edits take effect in the libfprint build directly.

Try it without installing, using libfprint's examples (prints are stored in `./test-storage.variant`):

```sh
G_MESSAGES_DEBUG=libfprint-elan0903 build/examples/enroll   # choose the finger by number
G_MESSAGES_DEBUG=libfprint-elan0903 build/examples/verify
```

The debug output shows touch quality, duplicate-area retries and match scores. The reader must be accessible
to your user (`linux/70-elan-0903.rules`, or run as root) and not in use by fprintd at the same time.

For a system install on Arch use `packaging/libfprint-elan0903` (see the top-level README).

## Behaviour

- **Open:** claims the interface, runs the init sequence (`analysis/PROTOCOL.md`), takes a background frame
  and a second empty frame to set the lift-detection threshold.
- **Capture:** arm (`40 31`), wait for the finger (`40 3f` returns `0x55`, no timeout, cancellable), read 20
  frames, stop (`00 0b`); then poll frames every 50 ms until the finger is lifted.
- **Quality:** finger area >= 35 % and sharpness >= 200000, otherwise a retry ("center finger" / "try again").
- **Enroll:** 12 accepted touches. A touch that matches an already enrolled touch with >= 85 % overlap is
  rejected as a duplicate (move the finger to a new spot).
- **Template:** `FPI_PRINT_RAW`, GVariant `(uqq@ay)` = version 1, width, height, int16 LE images. Features are
  recomputed from the images at every verify.
- **Verify / identify:** best score over the enrolled touches, accept at >= 0.55 (`E0903_MATCH_THRESHOLD`).

## Changing the matcher

The Python reference is `analysis/matcher2.py`. After porting a change to `e0903-match.c`:

```sh
make -C ctest                          # libe0903.so
.venv/bin/python analysis/validate_port.py   # C vs Python on the own dataset: 0 decision differences expected
```
