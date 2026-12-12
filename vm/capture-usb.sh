#!/usr/bin/env bash
# Record all USB traffic on the fingerprint reader's bus while Windows uses it.
# Run: sudo ./vm/capture-usb.sh <label>     e.g. enroll, verify, driver-install
# Stop with Ctrl+C. Open the file in Wireshark and filter: usb.idVendor == 0x04f3 || usb.device_address == <addr>
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "Run with sudo: sudo $0 <label>"; exit 1; }
LABEL=${1:-capture}
OUT_DIR=$(cd "$(dirname "$0")/.." && pwd)/captures
mkdir -p "$OUT_DIR"

LINE=$(lsusb -d 04f3:0903) || { echo "Fingerprint reader 04f3:0903 not found"; exit 1; }
BUS=$((10#$(awk '{print $2}' <<<"$LINE")))
DEV=$((10#$(awk '{print $4}' <<<"$LINE" | tr -d :)))
modprobe usbmon

OUT=$OUT_DIR/$(date +%Y%m%d-%H%M%S)-$LABEL.pcapng
echo "Reader is bus $BUS, device $DEV. Capturing usbmon$BUS -> $OUT"
echo "Wireshark filter for this device:  usb.bus_id == $BUS && usb.device_address == $DEV"
echo "(If the driver resets the reader its address can change; check lsusb afterwards.)"
OWNER=${SUDO_USER:-$(id -nu "${PKEXEC_UID:-0}" 2>/dev/null || echo root)}
trap 'chown "$OWNER": "$OUT" 2>/dev/null || true; echo; echo "Saved $OUT"' EXIT
dumpcap -q -i "usbmon$BUS" -w "$OUT"
