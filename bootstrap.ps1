$ErrorActionPreference = "Stop"

Write-Host "GBSV NFL local bootstrap"

if (-not (Test-Path ".git")) {
    git init
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example. Fill in secrets locally before provider probes."
}

New-Item -ItemType Directory -Force -Path "data" | Out-Null
if (-not (Test-Path "data/.gitkeep")) {
    New-Item -ItemType File -Force -Path "data/.gitkeep" | Out-Null
}

Write-Host ""
Write-Host "Next:"
Write-Host "1. Fill .env locally."
Write-Host "2. Open this folder in VS Code."
Write-Host "3. Ask the coding agent:"
Write-Host '   Read START_HERE.md and AGENTS.md completely and execute the First execution sequence. Do not merely summarize it.'
