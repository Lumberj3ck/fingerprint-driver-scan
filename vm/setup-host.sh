#!/usr/bin/env bash
# One-time host setup: KVM/libvirt, TPM + UEFI for Windows 11, Wireshark, usbmon.
# Run: sudo ./vm/setup-host.sh
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "Run with sudo: sudo $0"; exit 1; }
USER_NAME=${SUDO_USER:-$(id -nu "${PKEXEC_UID:-x}" 2>/dev/null || true)}
[[ -n $USER_NAME && $USER_NAME != root ]] || { echo "Run via sudo or pkexec from your normal user"; exit 1; }

echo "==> Installing packages"
pacman -S --needed --noconfirm \
  qemu-desktop libvirt virt-manager virt-install dnsmasq swtpm edk2-ovmf wireshark-qt

echo "==> Enabling libvirt"
systemctl enable --now libvirtd.service
virsh -c qemu:///system net-autostart default >/dev/null
virsh -c qemu:///system net-start default 2>/dev/null || true   # already running is fine

echo "==> Adding $USER_NAME to libvirt and wireshark groups (takes effect after re-login)"
usermod -aG libvirt,wireshark "$USER_NAME"

echo "==> VM image dir (btrfs: disable copy-on-write for VM disk performance)"
mkdir -p /var/lib/libvirt/images
chattr +C /var/lib/libvirt/images 2>/dev/null || true

echo "==> Loading usbmon now and on every boot (lets Wireshark see USB traffic)"
echo usbmon > /etc/modules-load.d/usbmon.conf
modprobe usbmon 2>/dev/null || echo "   (usbmon can't load on the running kernel; it will load after a reboot)"

echo "==> Letting the wireshark group read usbmon, so captures don't need root"
echo 'SUBSYSTEM=="usbmon", GROUP="wireshark", MODE="0640"' > /etc/udev/rules.d/50-usbmon-wireshark.rules
udevadm control --reload
udevadm trigger --subsystem-match=usbmon

echo
echo "Done. Next: download the Windows 11 ISO, then run:"
echo "  sudo ./vm/create-vm.sh ~/Downloads/Win11_*.iso"
