$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root

python -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python scripts/run_demo.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python scripts/publication_guard.py .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Output 'PASS_RELEASE_CHECK'

