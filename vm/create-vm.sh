#!/usr/bin/env bash
# Create the Windows 11 VM with the ELAN fingerprint reader (04f3:0903) passed through.
# Run: sudo ./vm/create-vm.sh /path/to/Win11.iso
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "Run with sudo: sudo $0 <iso>"; exit 1; }
VM=win11-fp
IMG_DIR=/var/lib/libvirt/images
ISO=$IMG_DIR/win11.iso
DISK=$IMG_DIR/$VM.qcow2

ISO_SRC=${1:-}
if [[ -z $ISO_SRC && -f $ISO ]]; then
  ISO_SRC=$ISO   # already moved there by an earlier run
fi
[[ -n $ISO_SRC ]] || { echo "Usage: sudo $0 /path/to/Win11.iso"; exit 1; }
[[ -f $ISO_SRC ]] || { echo "ISO not found: $ISO_SRC"; exit 1; }

if virsh -c qemu:///system dominfo "$VM" &>/dev/null; then
  echo "VM '$VM' already exists. Open it in virt-manager, or remove it with:"
  echo "  sudo virsh undefine $VM --nvram --tpm && sudo rm $DISK"
  exit 1
fi

# libvirt's qemu user can't read files in your home dir, so move the ISO next to the disk.
if [[ $ISO_SRC != "$ISO" ]]; then
  echo "==> Moving ISO to $ISO"
  mv -n "$ISO_SRC" "$ISO"
fi
chown root:root "$ISO"; chmod 644 "$ISO"

echo "==> Creating VM '$VM'"
virt-install --connect qemu:///system \
  --name "$VM" \
  --osinfo win11 \
  --memory 4096 --vcpus 4 --cpu host-passthrough \
  --boot firmware=efi,firmware.feature0.name=secure-boot,firmware.feature0.enabled=yes \
  --tpm backend.type=emulator,backend.version=2.0,model=tpm-crb \
  --disk path="$DISK",size=64,format=qcow2,bus=sata \
  --cdrom "$ISO" \
  --network network=default,model=e1000e \
  --graphics spice \
  --controller usb,model=qemu-xhci \
  --hostdev 0x04f3:0x0903 \
  --noautoconsole

echo
echo "VM started. Open virt-manager NOW and double-click '$VM':"
echo "Windows asks 'Press any key to boot from CD' for only ~5 seconds."
echo "Missed it? In virt-manager: Force Reset, then press a key."
