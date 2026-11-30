param([string]$Python)
$ErrorActionPreference = 'Stop'
$app = Join-Path $PSScriptRoot 'OSROKBOT'
$envDir = Join-Path $PSScriptRoot '.venv'
$exe = Join-Path $envDir 'Scripts/python.exe'

if (-not (Test-Path -LiteralPath $exe)) {
    if ($Python) {
        & $Python -m venv $envDir
    } elseif (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv --seed --python 3.12 $envDir
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        py -3 -m venv $envDir
    } else {
        python -m venv $envDir
    }
    if ($LASTEXITCODE) { throw 'Could not create the environment. Use -Python with the path to Python 3.11 or newer.' }
}
& $exe -c 'import sys; sys.exit(sys.version_info < (3, 11))'
if ($LASTEXITCODE) { throw 'Regent requires Python 3.11 or newer.' }
& $exe -m pip install -r (Join-Path $app 'requirements-advisor.txt')
if ($LASTEXITCODE) { throw 'Installing Regent dependencies failed. Rerun setup to retry.' }
Push-Location $app
try {
    & $exe -m unittest discover -s tests
    if ($LASTEXITCODE) { throw 'Regent verification failed.' }
    & $exe -c 'from perception.ocr_engine import pytesseract; print(pytesseract.get_tesseract_version()); assert "eng" in pytesseract.get_languages(), "English OCR data is missing"'
    if ($LASTEXITCODE) { throw 'Install Tesseract with English language data and rerun setup. The simulator is available.' }
} finally {
    Pop-Location
}
Write-Host 'Regent is ready. Run .\regent.ps1 advise --help or .\regent.ps1 benchmark.'
