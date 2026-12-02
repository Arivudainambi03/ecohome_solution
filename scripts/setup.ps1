<#
.SYNOPSIS
    One-time local setup for the EcoHome Energy Advisor (Windows PowerShell).

.DESCRIPTION
    1. Creates a virtual environment and installs requirements.txt
    2. Creates .env from .env.example if it does not exist
    3. Downloads and caches the local embedding model (all-MiniLM-L6-v2, ONNX)
    4. Creates the sample SQLite database (data/energy_data.db)
    5. Builds the local vector store (data/vectorstore)
    6. Optionally runs the unit tests

.EXAMPLE
    .\scripts\setup.ps1
    .\scripts\setup.ps1 -ResetData -RunTests
#>
param(
    [string]$Python = "python",
    [string]$VenvDir = ".venv",
    [switch]$ResetData,
    [switch]$SkipData,
    [switch]$RunTests
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Invoke-Step([string]$Message, [scriptblock]$Action) {
    Write-Host "==> $Message" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw "Step failed: $Message" }
}

if (-not (Test-Path $VenvDir)) {
    Invoke-Step "Creating virtual environment in $VenvDir" { & $Python -m venv $VenvDir }
}
$venvPython = Join-Path $VenvDir "Scripts\python.exe"

Invoke-Step "Installing dependencies" {
    & $venvPython -m pip install --upgrade pip
    & $venvPython -m pip install -r requirements.txt
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example - edit it and add your API key before running the agent." -ForegroundColor Yellow
}

Invoke-Step "Downloading local embedding model (first run only)" {
    & $venvPython -c "from local_embeddings import LocalEmbeddings; print('Embedding size:', len(LocalEmbeddings().embed_query('warm up')))"
}

if (-not $SkipData) {
    $dbArgs = @("scripts\create_database.py")
    if ($ResetData) { $dbArgs += "--reset" }
    if ($ResetData -or -not (Test-Path "data\energy_data.db")) {
        Invoke-Step "Creating sample database" { & $venvPython @dbArgs }
    } else {
        Write-Host "==> data\energy_data.db exists; skipping (use -ResetData to regenerate)" -ForegroundColor Cyan
    }
    Invoke-Step "Building vector store" { & $venvPython scripts\build_vectorstore.py }
}

if ($RunTests) {
    Invoke-Step "Running tests" { & $venvPython -m unittest discover -s tests -v }
}

Write-Host "`nSetup complete. Activate with: $VenvDir\Scripts\Activate.ps1" -ForegroundColor Green
