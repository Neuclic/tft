param([string]$DataDir = "E:\TFT\data\metatft_positions")
$s = Join-Path $DataDir "state\status.json"
if (Test-Path $s) { Get-Content $s -Encoding utf8 }
$lock = Join-Path $DataDir "state\collector.lock"
if (Test-Path $lock) { "lock: " + (Get-Content $lock -Raw) }
"raw files: " + (Get-ChildItem (Join-Path $DataDir "raw") -Filter *.json -ErrorAction SilentlyContinue).Count
