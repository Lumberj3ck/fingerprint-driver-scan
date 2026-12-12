# Replaces the installed ELAN WbfUsbDriver.dll with the patched copy from this CD
# (patch: ignore WdfDeviceAssignSxWakeSettings failure, which happens in VMs whose
# USB controller can't wake the system). Keeps a backup. Run via elan-patch.cmd as admin.
# Undo: elan-patch.ps1 -Restore
param([switch]$Restore)
$ErrorActionPreference = 'Stop'
$target = "$env:windir\System32\drivers\UMDF\WbfUsbDriver.dll"
$backup = "$env:windir\System32\drivers\UMDF\WbfUsbDriver.dll.orig"
$src    = Join-Path $PSScriptRoot 'patched\WbfUsbDriver.dll'

$dev = Get-PnpDevice -InstanceId 'USB\VID_04F3&PID_0903*' | Select-Object -First 1
if (-not $dev) { throw 'ELAN reader not found' }

Write-Host 'Disabling reader...'
Disable-PnpDevice -InstanceId $dev.InstanceId -Confirm:$false
Start-Sleep -Seconds 2

takeown /f $target | Out-Null
icacls $target /grant "*S-1-5-32-544:F" | Out-Null   # Administrators
if ($Restore) {
  if (-not (Test-Path $backup)) { throw "No backup at $backup" }
  Copy-Item $backup $target -Force
  Write-Host 'Original driver restored.'
} else {
  if (-not (Test-Path $backup)) { Copy-Item $target $backup }
  Copy-Item $src $target -Force
  Write-Host 'Patched driver installed (backup: WbfUsbDriver.dll.orig).'
}

Write-Host 'Enabling reader...'
Enable-PnpDevice -InstanceId $dev.InstanceId -Confirm:$false
Start-Sleep -Seconds 8
$d = Get-PnpDevice -InstanceId $dev.InstanceId
$pc = (Get-PnpDeviceProperty -InstanceId $dev.InstanceId -KeyName DEVPKEY_Device_ProblemCode).Data
Write-Host ''
Write-Host "Reader status: $($d.Status)   ProblemCode: $pc" -ForegroundColor Cyan
if ($d.Status -eq 'OK') { Write-Host 'Driver started! Try Settings > Accounts > Sign-in options > Fingerprint.' -ForegroundColor Green }
