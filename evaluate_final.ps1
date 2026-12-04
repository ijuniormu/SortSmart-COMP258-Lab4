$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path $python)) { throw 'Create the project virtual environment first.' }
# Use the offline mode so the professor can reproduce the evaluation without a key.
$env:SORTSMART_MODE = 'offline'
& $python scripts/final_evaluation.py
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed. Check the output above.' }
