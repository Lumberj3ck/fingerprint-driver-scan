# Patched WbfUsbDriver.dll 3.5.11001.11201 (VM only)

Original: ../elan-3.5.11001.11201/WbfUsbDriver.dll (image-based ELAN driver for USB\VID_04F3&PID_0903 only).
Change: Driver_AddDevice ignores the result of SetPowerPolicy() (S0 idle + Sx wake setup fails with
STATUS_POWER_STATE_INVALID in a QEMU VM because the USB controller reports no wake capability).

    VA 0x180009dbd (file 0x91bd): 8b d8  mov ebx,eax -> 31 db  xor ebx,ebx
