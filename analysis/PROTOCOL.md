# ELAN 04f3:0903 protocol notes (from Windows driver 3.5.11001.11201)

Source: USB captures in `../captures/` taken on the Linux host (usbmon) while Windows 11 in a KVM VM
ran ELAN's image-based WBF driver 3.5.11001.11201 (with the VM power-policy patch, see
`../windows-driver/patched-3.5/README.md`). Clean-room notes: behaviour only, no vendor code.

## Transport

- Command OUT: bulk EP 0x01, 2-3 byte commands.
- Short replies: bulk EP 0x83.
- Image data: bulk EP 0x82.
- Firmware version reported: `0x0170`.

## Sensor

- **80 x 80 pixels, uint16 little-endian**, 12,800 bytes per frame (`00 09`).
- Raw values are about 2,900-3,700. Background (no finger) mean is about 2,980.
  Subtract a no-finger frame to get ridges.
- Press sensor: a static finger gives a clean full frame; no swiping needed.

## Commands seen

| Cmd (hex)      | Reply            | Notes |
|----------------|------------------|-------|
| `00 0b`        | (none)           | stop / idle. Sent at init and after each capture in verify |
| `40 21 08`     | 1 byte (`4f`)    | init: register/info read? |
| `40 21 09`     | 1 byte (`4f`)    | init |
| `40 21 0a`     | 1 byte (`21`)    | init, sent twice |
| `40 19`        | 2 bytes `01 70`  | firmware version |
| `40 2a`        | 2 bytes `00 00`  | init, unknown |
| `40 1c`        | 1 byte `04`      | init, unknown |
| `40 46`        | 1 byte `30`      | init, unknown |
| `40 47`        | 1 byte `02`      | init, unknown |
| `00 09`        | 12,800 bytes     | read one frame (EP 0x82) |
| `40 24`        | 2 bytes `0b 83`  | init, after a frame: calibration mean? |
| `40 31`        | (none)           | arm before each touch (libfprint: "LED on") |
| `40 3f`        | 1 byte `55`      | **wait for finger**; reply arrives when a finger touches |

Not used by Windows for this reader: the `40 ff xx` match-on-chip family (driver 3.11 uses it and loops
forever on `40 ff 00` because this firmware doesn't support it).

## Flows

**Init** (device start): `00 0b`, `40 21 08`, `40 21 09`, `40 21 0a` x2, `40 19`, `40 2a`, `40 1c`,
`40 46`, `40 47`, `00 09` (background frame), `40 24`.

**Per touch (enroll and verify):** `40 31` -> `40 3f` (blocks until `55`) -> `00 09` repeated
(enroll: ~20 frames per touch; verify: 4-40, stops early) -> `00 0b` (verify).

**Enroll** took 19 touch cycles for 10-15 accepted touches (registry defaults: AcceptSampleHint=15,
CoveragePercent=80, EnrollAreaCenterCount=6). Matching happens on the host (EngineAdapter.dll);
no match result travels over USB.

## Implications for a Linux driver

- libfprint's `elan` driver already knows these commands but forces swipe mode and stitches frames.
- Better: press mode (`40 31`, `40 3f`, read frames until stable, pick or average the best),
  then enroll 10-15 partial 80x80 samples and match with an algorithm made for small partial prints.
