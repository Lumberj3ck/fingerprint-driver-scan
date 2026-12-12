#!/usr/bin/env bash
# Gives the VM network access when a host firewall blocks libvirt's NAT bridge (virbr0).
#  - ufw: by default it drops DHCP/DNS from the VM to the host and forwarded traffic.
#    These rules are persistent and only cover virbr0 (the VM-only bridge).
#  - Docker: sets the FORWARD policy to DROP. Its rule is NOT persistent; rerun after reboot/Docker restart.
# Run: sudo ./vm/fix-vm-net.sh
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "Run with sudo: sudo $0"; exit 1; }

if command -v ufw >/dev/null && ufw status | grep -q '^Status: active'; then
  echo "==> ufw: allowing DHCP/DNS from the VM and forwarding through virbr0"
  ufw allow in on virbr0 comment 'libvirt VM bridge: DHCP/DNS to host'
  ufw route allow in on virbr0 comment 'libvirt VM bridge: forward out'
  ufw route allow out on virbr0 comment 'libvirt VM bridge: forward back'
fi

if iptables -L DOCKER-USER -n &>/dev/null; then
  echo "==> Docker: allowing virbr0 through DOCKER-USER"
  for dir in -i -o; do
    iptables -C DOCKER-USER "$dir" virbr0 -j ACCEPT 2>/dev/null ||
      iptables -I DOCKER-USER "$dir" virbr0 -j ACCEPT
  done
fi
echo "Done. In Windows, the network should come up within ~30 s (or unplug/replug the NIC in virt-manager)."
