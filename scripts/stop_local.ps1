[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$workflowPorts = 7072, 9091, 10000, 10001, 10002

function Test-RepositoryScopedProcess {
    param(
        [Parameter(Mandatory)]
        [int]$ProcessId
    )

    $currentProcessId = $ProcessId
    for ($depth = 0; $depth -lt 6 -and $currentProcessId -gt 0; $depth++) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$currentProcessId"
        if (-not $process) {
            return $false
        }
        if ($process.CommandLine -and $process.CommandLine.Contains($repositoryRoot)) {
            return $true
        }
        $currentProcessId = $process.ParentProcessId
    }

    return $false
}

$owners = $workflowPorts |
    ForEach-Object {
        Get-NetTCPConnection -LocalPort $_ -State Listen -ErrorAction SilentlyContinue
    } |
    Select-Object -ExpandProperty OwningProcess -Unique

foreach ($ownerProcessId in $owners) {
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$ownerProcessId"
    if (-not $owner) {
        continue
    }
    if (-not (Test-RepositoryScopedProcess -ProcessId $ownerProcessId)) {
        throw "Refusing to stop unscoped process $ownerProcessId."
    }
    Stop-Process -Id $ownerProcessId -Force
}

$remainingPorts = $workflowPorts | Where-Object {
    Get-NetTCPConnection -LocalPort $_ -State Listen -ErrorAction SilentlyContinue
}
if ($remainingPorts) {
    throw "Local workflow cleanup left listening ports: $($remainingPorts -join ', ')."
}

Write-Host "Repository-local Functions, debugger, and storage services are stopped."