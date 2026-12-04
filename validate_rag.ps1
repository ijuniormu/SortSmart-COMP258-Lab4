$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $python scripts/build_index.py --chunk-size 120 --overlap 20 --name setting_a
if ($LASTEXITCODE -ne 0) { throw 'Index A failed' }
& $python scripts/build_index.py --chunk-size 220 --overlap 40 --name setting_b
if ($LASTEXITCODE -ne 0) { throw 'Index B failed' }
& $python scripts/validate_retrieval.py
if ($LASTEXITCODE -ne 0) { throw 'Validation failed' }
