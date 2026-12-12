# Replaces the ELAN 3.11 match-on-chip driver (doesn't work with this reader's firmware) with the
# image-based 3.5.11001.11201 driver, then swaps in the VM power-policy patch.
# Run via elan-switch-driver.cmd as administrator.
$ErrorActionPreference = 'Stop'
$cd = $PSScriptRoot
$inf = Join-Path $cd 'drv35\WbfUsbDriver.inf'
$patched = Join-Path $cd 'drv35-patched\WbfUsbDriver.dll'
$target = "$env:windir\System32\drivers\UMDF\WbfUsbDriver.dll"

function Get-ElanDev { Get-PnpDevice -InstanceId 'USB\VID_04F3&PID_0903*' | Select-Object -First 1 }

Write-Host '1/5 Removing installed ELAN WbfUsbDriver packages (3.11)...'
$blocks = (pnputil /enum-drivers | Out-String) -split "(\r?\n){2,}"
foreach ($b in $blocks) {
  if ($b -match 'Original Name:\s+wbfusbdriver\.inf' -and $b -match 'Published Name:\s+(oem\d+\.inf)') {
    $oem = $Matches[1]
    $ver = if ($b -match 'Driver Version:\s+(.+)') { $Matches[1].Trim() } else { '?' }
    Write-Host "   deleting $oem ($ver)"
    pnputil /delete-driver $oem /uninstall /force | Out-Null
  }
}
Start-Sleep -Seconds 3

Write-Host '2/5 Installing ELAN 3.5.11001.11201 (image-based)...'
pnputil /add-driver $inf /install | Out-Host
Start-Sleep -Seconds 5

$dev = Get-ElanDev
if (-not $dev) { throw 'ELAN reader not found' }
Write-Host '3/5 Disabling reader to swap in the patched DLL...'
Disable-PnpDevice -InstanceId $dev.InstanceId -Confirm:$false
Start-Sleep -Seconds 2
takeown /f $target | Out-Null
icacls $target /grant "*S-1-5-32-544:F" | Out-Null
Copy-Item $target "$target.orig35" -Force
Copy-Item $patched $target -Force

Write-Host '4/5 Enabling logging and the reader...'
$k = 'HKLM:\SYSTEM\CurrentControlSet\Control\ElanFP\OtherSetting'
New-Item -Path $k -Force | Out-Null
foreach ($v in 'LOG_SWITCH','ENABLE_LOG_TO_FILE','Enable_BMP_Save','Enable_TXT_Save') { Set-ItemProperty -Path $k -Name $v -Value 1 -Type DWord }
Enable-PnpDevice -InstanceId $dev.InstanceId -Confirm:$false
Start-Sleep -Seconds 10

Write-Host '5/5 Result:'
$d = Get-PnpDevice -InstanceId $dev.InstanceId
$pc = (Get-PnpDeviceProperty -InstanceId $dev.InstanceId -KeyName DEVPKEY_Device_ProblemCode).Data
$ver = (Get-PnpDeviceProperty -InstanceId $dev.InstanceId -KeyName DEVPKEY_Device_DriverVersion).Data
Write-Host "Reader status: $($d.Status)   ProblemCode: $pc   Driver: $ver" -ForegroundColor Cyan
if ($d.Status -eq 'OK') { Write-Host 'Driver started! Next: Settings > Accounts > Sign-in options > Fingerprint.' -ForegroundColor Green }
