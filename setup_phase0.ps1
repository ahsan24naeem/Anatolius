# Antinous Phase 0 Setup Script (keeps ALL venv, pip, temp, and model caches on D:)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$CacheRoot = Join-Path $Root ".cache"
foreach ($sub in @("pip", "tmp", "huggingface", "sentence_transformers", "torch")) {
    New-Item -ItemType Directory -Path (Join-Path $CacheRoot $sub) -Force | Out-Null
}
New-Item -ItemType Directory -Path (Join-Path $Root "results") -Force | Out-Null

$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:TEMP = Join-Path $CacheRoot "tmp"
$env:TMP = Join-Path $CacheRoot "tmp"
$env:HF_HOME = Join-Path $CacheRoot "huggingface"
$env:SENTENCE_TRANSFORMERS_HOME = Join-Path $CacheRoot "sentence_transformers"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"

Write-Host "Using system Python:"
python --version

Write-Host "Creating virtual environment in $Root\.venv ..."
python -m venv .venv
if ($LASTEXITCODE -ne 0 -or -not (Test-Path "$Root\.venv\Scripts\Activate.ps1")) {
    Write-Error "Failed to create virtual environment in $Root\.venv."
    exit 1
}

& "$Root\.venv\Scripts\Activate.ps1"

Write-Host "Upgrading pip and installing CPU-only PyTorch..."
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu

Write-Host "Installing project requirements..."
pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example (LLM_BACKEND=fake)."
}

Write-Host "`nRunning smoke test (1st call - populates cache)..."
python scripts/smoke_test.py

Write-Host "`nRunning smoke test (2nd call - verifies cache hit)..."
python scripts/smoke_test.py

Write-Host "`nRunning pytest with LLM_BACKEND=fake..."
$env:LLM_BACKEND = "fake"
pytest -v
