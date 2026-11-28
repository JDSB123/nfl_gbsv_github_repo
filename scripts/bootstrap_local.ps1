[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$toolRoot = Join-Path $repositoryRoot ".tools/functions-core-tools"
$toolManifest = Join-Path $toolRoot "package.json"
$toolBinRoot = Join-Path $toolRoot "node_modules/.bin"
$funcExecutable = if ($IsWindows) { "func.cmd" } else { "func" }
$azuriteExecutable = if ($IsWindows) { "azurite.cmd" } else { "azurite" }
$funcCommand = Join-Path $toolBinRoot $funcExecutable
$azuriteCommand = Join-Path $toolBinRoot $azuriteExecutable

function Get-ToolVersion {
    param(
        [Parameter(Mandatory)]
        [string]$Command
    )

    if (-not (Test-Path $Command)) {
        return $null
    }

    try {
        $versionOutput = & $Command --version 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $versionOutput) {
            return $null
        }
        return ($versionOutput | Select-Object -First 1).Trim()
    } catch {
        return $null
    }
}

$manifest = Get-Content $toolManifest -Raw | ConvertFrom-Json
$expectedFuncVersion = $manifest.dependencies."azure-functions-core-tools"
$expectedAzuriteVersion = $manifest.dependencies.azurite
$installedFuncVersion = Get-ToolVersion -Command $funcCommand
$installedAzuriteVersion = Get-ToolVersion -Command $azuriteCommand

if (
    $installedFuncVersion -ne $expectedFuncVersion -or
    $installedAzuriteVersion -ne $expectedAzuriteVersion
) {
    Write-Host "Restoring repository-local Functions and storage tools..."
    & npm ci --prefix $toolRoot
    if ($LASTEXITCODE -ne 0) {
        throw "Azure Functions Core Tools restore failed with exit code $LASTEXITCODE."
    }

    $installedFuncVersion = Get-ToolVersion -Command $funcCommand
    $installedAzuriteVersion = Get-ToolVersion -Command $azuriteCommand
    if (
        $installedFuncVersion -ne $expectedFuncVersion -or
        $installedAzuriteVersion -ne $expectedAzuriteVersion
    ) {
        throw "Repository-local Functions and storage tools were not restored correctly."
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