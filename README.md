# Regent Gaming Pilot

Regent provides a read-only Rise of Kingdoms resource advisor and a headless strategy simulator.

## Windows setup

Install Python 3.11 or newer (or uv), and Tesseract OCR with English language data. Put Tesseract on PATH or use its default Windows installation directory. From the repository root, run:

```powershell
.\setup.ps1
.\regent.ps1 advise --image city.png --need food=15K
.\regent.ps1 advise --window --need wood=2K
.\regent.ps1 benchmark
```

Setup creates a local virtual environment, installs the advisor and simulator dependencies, runs the regression suite, and checks Tesseract. Rerunning setup reuses the environment. To select an interpreter on first setup, use `.\setup.ps1 -Python 'C:\path\to\python.exe'`.

See [the project guide](OSROKBOT/README.md) for screenshot framing, window capture, and benchmark options.
