# Launch the supervisor hidden in the background (survives closing this shell).
param([string]$DataDir = "E:\TFT\data\metatft_positions")
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$stop = Join-Path $DataDir "STOP"
if (Test-Path $stop) { Remove-Item $stop -Force }
$p = Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -PassThru -ArgumentList @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $here "run_collector.ps1"), "-DataDir", $DataDir
)
"supervisor started pid=$($p.Id)"
