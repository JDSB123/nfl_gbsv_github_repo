[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$toolRoot = Join-Path $repositoryRoot ".tools\functions-core-tools"
$toolManifest = Join-Path $toolRoot "package.json"
$funcCommand = Join-Path $toolRoot "node_modules\.bin\func.cmd"
$azuriteCommand = Join-Path $toolRoot "node_modules\\.bin\\azurite.cmd"

$manifest = Get-Content $toolManifest -Raw | ConvertFrom-Json
$expectedFuncVersion = $manifest.dependencies."azure-functions-core-tools"
$expectedAzuriteVersion = $manifest.dependencies.azurite
$installedFuncVersion = if (Test-Path $funcCommand) {
    (& $funcCommand --version).Trim()
} else {
    $null
}
$installedAzuriteVersion = if (Test-Path $azuriteCommand) {
    (& $azuriteCommand --version).Trim()
} else {
    $null
}

if (
    $installedFuncVersion -ne $expectedFuncVersion -or
    $installedAzuriteVersion -ne $expectedAzuriteVersion
) {
    Write-Host "Restoring repository-local Functions and storage tools..."
    & npm ci --prefix $toolRoot
    if ($LASTEXITCODE -ne 0) {
        throw "Azure Functions Core Tools restore failed with exit code $LASTEXITCODE."
    }
}

Write-Host "Synchronizing the frozen Python environment..."
& uv sync --frozen --all-groups
if ($LASTEXITCODE -ne 0) {
    throw "Python environment synchronization failed with exit code $LASTEXITCODE."
}

Write-Host (
    "Local environment ready: Functions Core Tools $expectedFuncVersion, " +
    "Azurite $expectedAzuriteVersion, and locked Python dependencies."
)