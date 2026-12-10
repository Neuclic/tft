# Ask the collector + supervisor to stop gracefully (checked between requests).
param([string]$DataDir = "E:\TFT\data\metatft_positions")
New-Item -ItemType File -Force (Join-Path $DataDir "STOP") | Out-Null
"STOP file created; collector exits after its current request, supervisor exits within ~60s."
