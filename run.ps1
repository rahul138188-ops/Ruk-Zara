$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path $python)) { Write-Host 'Run setup.bat first.'; exit 1 }
& $python -m scripts.launch
exit $LASTEXITCODE
