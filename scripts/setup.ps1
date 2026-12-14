$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$environment = Join-Path $root '.venv-repro'
$python = Join-Path $environment 'Scripts/python.exe'

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable exited with code $LASTEXITCODE."
    }
}

if (-not (Test-Path -LiteralPath $python)) {
    Invoke-Checked 'py' @('-3.12', '-m', 'venv', $environment)
}
Invoke-Checked $python @('-c', 'import struct, sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and struct.calcsize("P") == 8 else "Python 3.12 x64 is required.")')
Invoke-Checked $python @('-m', 'pip', 'install', '--index-url', 'https://pypi.org/simple', '-r', (Join-Path $root 'requirements.txt'))
Invoke-Checked $python @('-m', 'pip', 'install', '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch==2.15.0+cpu')
Invoke-Checked $python @('-m', 'pip', 'check')
Invoke-Checked $python @('-m', 'ipykernel', 'install', '--sys-prefix', '--name', 'sleep_stage', '--display-name', 'Python (Sleep Stage CPU)')
