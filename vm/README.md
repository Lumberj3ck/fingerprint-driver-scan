# Windows 11 VM for sniffing the ELAN 04f3:0903 driver

Windows runs in KVM with the fingerprint reader passed through. The Linux host records
the USB traffic with usbmon, so nothing needs to be installed inside Windows for capturing.

1. `sudo ./vm/setup-host.sh`, then log out and back in (for the libvirt and wireshark groups).
2. Download the Windows 11 x64 ISO from https://www.microsoft.com/software-download/windows11
   ("Download Windows 11 Disk Image (ISO) for x64 devices", ~7 GB).
3. `sudo ./vm/create-vm.sh ~/Downloads/Win11_*.iso`, then open virt-manager right away and press a key to boot from the CD.
4. Install Windows. No product key is needed ("I don't have a product key"); it runs unactivated.
   - Local account instead of a Microsoft account: at the network screen press Shift+F10 and run
     `start ms-cxh:localonly`. Microsoft keeps changing this; if it doesn't work, a Microsoft account is fine too.
5. In Windows, check Device Manager > Biometric devices. Windows Update usually installs the ELAN driver;
   if not, get "ELAN Fingerprint driver" for the M1603QA from ASUS support.
6. Capture each step separately (Ctrl+C to stop), with the action done in Windows while it runs:
   - `sudo ./vm/capture-usb.sh driver-install` (start before the driver loads / before booting the VM)
   - `sudo ./vm/capture-usb.sh enroll` (Settings > Accounts > Sign-in options > Fingerprint)
   - `sudo ./vm/capture-usb.sh verify` (lock with Win+L, unlock with your finger)
   Files go to `captures/`.

No internet in Windows? Docker's firewall may be blocking it: `sudo ./vm/fix-docker-net.sh`.

While the VM runs, the reader belongs to Windows; Linux gets it back when the VM shuts down.

Remove everything: `sudo virsh destroy win11-fp; sudo virsh undefine win11-fp --nvram --tpm; sudo rm /var/lib/libvirt/images/win11*`
