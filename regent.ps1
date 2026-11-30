$exe = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw 'Run setup.ps1 first.' }
& $exe (Join-Path $PSScriptRoot 'OSROKBOT/main.py') @args
exit $LASTEXITCODE
