# Supervisor for the MetaTFT positioning collector.
# Keeps collect_metatft_positions.py running; restarts it if it exits.
# Stop everything gracefully: create E:\TFT\data\metatft_positions\STOP
#   (the supervisor then exits and removes nothing else).
param(
    [string]$DataDir = "E:\TFT\data\metatft_positions",
    [string]$Python = "E:\OneDragon\.install\python\cpython-3.11.12-windows-x86_64-none\python.exe",
    [double]$ApiDelay = 4.0,
    [double]$MatchDelay = 6.0
)
$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$script = Join-Path $here "collect_metatft_positions.py"
$stop = Join-Path $DataDir "STOP"
$supLog = Join-Path $DataDir "logs\supervisor.log"
New-Item -ItemType Directory -Force (Join-Path $DataDir "logs") | Out-Null
$env:PYTHONIOENCODING = "utf-8"

while ($true) {
    if (Test-Path $stop) {
        "$(Get-Date -Format s) supervisor: STOP present, exiting" | Add-Content -Encoding utf8 $supLog
        break
    }
    "$(Get-Date -Format s) supervisor: starting collector" | Add-Content -Encoding utf8 $supLog
    & $Python $script --data-dir $DataDir --api-delay $ApiDelay --match-delay $MatchDelay *>> (Join-Path $DataDir "logs\collector_stdout.log")
    $code = $LASTEXITCODE
    "$(Get-Date -Format s) supervisor: collector exited code=$code" | Add-Content -Encoding utf8 $supLog
    if (Test-Path $stop) { break }
    Start-Sleep -Seconds 60
}
