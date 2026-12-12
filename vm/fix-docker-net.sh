#!/usr/bin/env bash
# Only needed if Windows in the VM has no internet. Docker sets the firewall's FORWARD
# policy to DROP, which can block libvirt's NAT network (virbr0). This allows it again.
# Not persistent: rerun after a reboot or Docker restart.
# Run: sudo ./vm/fix-docker-net.sh
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "Run with sudo: sudo $0"; exit 1; }
if ! iptables -L DOCKER-USER -n &>/dev/null; then
  echo "No DOCKER-USER chain found; Docker isn't the cause. Check: sudo virsh net-list --all"
  exit 0
fi
for dir in -i -o; do
  iptables -C DOCKER-USER "$dir" virbr0 -j ACCEPT 2>/dev/null ||
    iptables -I DOCKER-USER "$dir" virbr0 -j ACCEPT
done
echo "virbr0 traffic allowed through Docker's FORWARD rules."
