# Patched WbfUsbDriver.dll (VM only)

Original: ../elan-3.11.12011.10041/WbfUsbDriver.dll (ELAN 3.11.12011.10041, WHQL).

Change: in the device-add path, the result of the driver's SetPowerPolicy() (WdfDeviceAssignS0IdleSettings +
WdfDeviceAssignSxWakeSettings) is ignored. In a QEMU VM the USB controller reports no wake capability, so both
calls return STATUS_POWER_STATE_INVALID (0xC00002D3) and the driver failed with Code 31.

    VA 0x18000f48f (file 0xe88f): 8b d8  mov ebx,eax  -> 31 db  xor ebx,ebx
    VA 0x18000f491 (file 0xe891): 85 c0  test eax,eax -> 31 c0  xor eax,eax

Install in the VM with vm/guest/elan-patch.cmd (keeps WbfUsbDriver.dll.orig as backup).
