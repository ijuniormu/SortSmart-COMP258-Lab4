$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = '.\.venv\Scripts\python.exe'
# Retrain with the installed Keras version to avoid incompatible saved configs.
& $python src/router/train.py
if ($LASTEXITCODE -ne 0) { throw 'Router training failed' }
& $python scripts/build_index.py --chunk-size 120 --overlap 20 --name setting_a
if ($LASTEXITCODE -ne 0) { throw 'Index build failed' }
& $python -m uvicorn lab4_app:app --host 127.0.0.1 --port 8000
