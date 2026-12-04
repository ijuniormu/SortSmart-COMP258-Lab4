$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe -m scripts.complete_router
if ($LASTEXITCODE -ne 0) { throw 'Router training failed.' }
