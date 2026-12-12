#!/usr/bin/env bash
# Record all USB traffic on the fingerprint reader's bus while Windows uses it.
# Run as your normal user (needs the wireshark group + usbmon udev rule from setup-host.sh):
#   ./vm/capture-usb.sh <label>     e.g. enroll, verify, driver-init
# Stop with Ctrl+C (or kill the process). Files go to captures/.
set -euo pipefail
LABEL=${1:-capture}
OUT_DIR=$(cd "$(dirname "$0")/.." && pwd)/captures
mkdir -p "$OUT_DIR"

LINE=$(lsusb -d 04f3:0903) || { echo "Fingerprint reader 04f3:0903 not found"; exit 1; }
BUS=$((10#$(awk '{print $2}' <<<"$LINE")))
DEV=$((10#$(awk '{print $4}' <<<"$LINE" | tr -d :)))
[[ -r /dev/usbmon$BUS ]] || {
  echo "/dev/usbmon$BUS not readable. Run 'sudo ./vm/setup-host.sh' and make sure you're in the wireshark group (re-login)."
  exit 1
}

OUT=$OUT_DIR/$(date +%Y%m%d-%H%M%S)-$LABEL.pcapng
echo "Reader is bus $BUS, device $DEV. Capturing usbmon$BUS -> $OUT"
echo "Wireshark filter for this device:  usb.bus_id == $BUS && usb.device_address == $DEV"
echo "(If the driver resets the reader its address can change; check lsusb afterwards.)"
exec dumpcap -q -i "usbmon$BUS" -w "$OUT"
