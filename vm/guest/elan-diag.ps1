# Collects why the ELAN fingerprint driver (USB\VID_04F3&PID_0903) fails to start.
# Run via elan-diag.cmd (as administrator). Output: Desktop\elan-diag
$ErrorActionPreference = 'Continue'
$out = Join-Path ([Environment]::GetFolderPath('Desktop')) 'elan-diag'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$devFilter = 'USB\VID_04F3&PID_0903*'
$umdfLog = 'Microsoft-Windows-DriverFrameworks-UserMode/Operational'

Write-Host '1/5 Enabling the user-mode driver framework log...'
wevtutil sl $umdfLog /e:true 2>$null

Write-Host '2/5 Restarting the fingerprint reader...'
$dev = Get-PnpDevice -InstanceId $devFilter -ErrorAction SilentlyContinue | Select-Object -First 1
if ($dev) {
  Disable-PnpDevice -InstanceId $dev.InstanceId -Confirm:$false -ErrorAction SilentlyContinue
  Start-Sleep -Seconds 2
  Enable-PnpDevice -InstanceId $dev.InstanceId -Confirm:$false -ErrorAction SilentlyContinue
  Start-Sleep -Seconds 8
} else { Write-Host '   Reader not found!' -ForegroundColor Red }

Write-Host '3/5 Device status...'
$summary = @()
if ($dev) {
  $props = Get-PnpDeviceProperty -InstanceId $dev.InstanceId -KeyName `
    DEVPKEY_Device_ProblemCode, DEVPKEY_Device_ProblemStatus, DEVPKEY_Device_DriverVersion, DEVPKEY_Device_Service, DEVPKEY_Device_LowerFilters -ErrorAction SilentlyContinue
  $props | Format-Table KeyName, Data -AutoSize | Out-String -Width 200 | Set-Content "$out\device.txt"
  $pc = ($props | Where-Object KeyName -eq 'DEVPKEY_Device_ProblemCode').Data
  $ps = ($props | Where-Object KeyName -eq 'DEVPKEY_Device_ProblemStatus').Data
  $summary += "Status: $((Get-PnpDevice -InstanceId $dev.InstanceId).Status)   ProblemCode: $pc   ProblemStatus: 0x{0:X8}" -f [uint32]$ps
}
try {
  $dg = Get-CimInstance -Namespace root\Microsoft\Windows\DeviceGuard -ClassName Win32_DeviceGuard -ErrorAction Stop
  $summary += "VBS status: $($dg.VirtualizationBasedSecurityStatus) (0=off 1=configured 2=running)   Services running: $($dg.SecurityServicesRunning -join ',')"
} catch { $summary += 'VBS status: unknown' }
$summary += "Windows build: $([Environment]::OSVersion.Version)"

Write-Host '4/5 Collecting logs...'
Get-WinEvent -LogName $umdfLog -MaxEvents 60 -ErrorAction SilentlyContinue |
  Format-List TimeCreated, Id, LevelDisplayName, Message | Out-String -Width 300 | Set-Content "$out\umdf-operational.txt"
Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=(Get-Date).AddHours(-3)} -ErrorAction SilentlyContinue |
  Where-Object { $_.ProviderName -match 'DriverFrameworks|WUDF|Kernel-PnP|UserPnp' -or $_.Message -match 'VID_04F3' } |
  Select-Object -First 60 | Format-List TimeCreated, ProviderName, Id, Message | Out-String -Width 300 | Set-Content "$out\system-events.txt"
Get-WinEvent -LogName 'Microsoft-Windows-Biometrics/Operational' -MaxEvents 30 -ErrorAction SilentlyContinue |
  Format-List TimeCreated, Id, LevelDisplayName, Message | Out-String -Width 300 | Set-Content "$out\biometrics.txt"
if (Test-Path "$env:windir\INF\setupapi.dev.log") {
  Get-Content "$env:windir\INF\setupapi.dev.log" -Tail 400 | Set-Content "$out\setupapi-tail.txt"
}
$found = @()
$roots = @("$env:windir\ServiceProfiles\LocalService\AppData\Local\Temp", "$env:windir\ServiceProfiles\LocalSystem\AppData\Local\Temp",
           "$env:windir\Temp", "$env:windir\SystemTemp", "$env:windir\System32\config\systemprofile\AppData\Local\Temp", "C:\")
foreach ($r in $roots) {
  $p = Join-Path $r 'ELAN WBF LOG'
  if (Test-Path $p) { $found += $p; Copy-Item -Recurse -Force $p (Join-Path $out ("elanlog-" + ($r -replace '[:\\ ]', '_'))) }
}
$summary += if ($found) { "ELAN log found: $($found -join '; ')" } else { 'ELAN log: NOT found in any temp folder' }

Write-Host '5/5 Last framework errors:'
$errs = Get-WinEvent -LogName $umdfLog -MaxEvents 40 -ErrorAction SilentlyContinue | Where-Object Level -le 3 | Select-Object -First 5
$summary += ''
$summary += 'Recent UMDF warnings/errors:'
if ($errs) { $errs | ForEach-Object { $summary += "  [$($_.Id)] $(($_.Message -split "`n")[0..2] -join ' ')" } } else { $summary += '  (none)' }

$summary | Set-Content "$out\SUMMARY.txt"
Write-Host ''
Write-Host '================ SUMMARY (screenshot this) ================' -ForegroundColor Cyan
$summary | ForEach-Object { Write-Host $_ }
Write-Host "Full output: $out"
