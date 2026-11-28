[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$workflowPorts = 7072, 9091, 10000, 10001, 10002

function Test-WindowsRepositoryScopedProcess {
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

function Get-LinuxParentProcessId {
    param(
        [Parameter(Mandatory)]
        [int]$ProcessId
    )

    $statPath = "/proc/$ProcessId/stat"
    if (-not (Test-Path $statPath)) {
        return 0
    }
    $stat = Get-Content $statPath -Raw
    if ($stat -match '^\d+ \(.+\) \S+ (\d+)') {
        return [int]$Matches[1]
    }
    return 0
}

function Get-LinuxCommandLine {
    param(
        [Parameter(Mandatory)]
        [int]$ProcessId
    )

    $cmdlinePath = "/proc/$ProcessId/cmdline"
    if (-not (Test-Path $cmdlinePath)) {
        return ""
    }
    return (Get-Content $cmdlinePath -Raw).Replace([char]0, " ")
}

function Test-LinuxRepositoryScopedProcess {
    param(
        [Parameter(Mandatory)]
        [int]$ProcessId
    )

    $currentProcessId = $ProcessId
    for ($depth = 0; $depth -lt 6 -and $currentProcessId -gt 0; $depth++) {
        $commandLine = Get-LinuxCommandLine -ProcessId $currentProcessId
        if ($commandLine.Contains($repositoryRoot)) {
            return $true
        }
        $currentProcessId = Get-LinuxParentProcessId -ProcessId $currentProcessId
    }

    return $false
}

function Get-LinuxListeningSocketInodes {
    param(
        [Parameter(Mandatory)]
        [int[]]$Ports
    )

    $wantedPorts = @{}
    foreach ($port in $Ports) {
        $wantedPorts[$port.ToString("X4").ToUpperInvariant()] = $true
    }

    $inodes = New-Object 'System.Collections.Generic.HashSet[string]'
    foreach ($path in "/proc/net/tcp", "/proc/net/tcp6") {
        if (-not (Test-Path $path)) {
            continue
        }
        Get-Content $path | Select-Object -Skip 1 | ForEach-Object {
            $fields = $_.Trim() -split '\s+'
            if ($fields.Count -lt 10 -or $fields[3] -ne "0A") {
                return
            }
            $localPort = ($fields[1] -split ':')[-1].ToUpperInvariant()
            if ($wantedPorts.ContainsKey($localPort)) {
                [void]$inodes.Add($fields[9])
            }
        }
    }
    return ,$inodes
}

function Get-LinuxSocketOwnerProcessIds {
    param(
        [Parameter(Mandatory)]
        [System.Collections.Generic.HashSet[string]]$Inodes
    )

    $owners = New-Object 'System.Collections.Generic.HashSet[int]'
    if ($Inodes.Count -eq 0) {
        return ,$owners
    }

    Get-ChildItem /proc -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^\d+$' } |
        ForEach-Object {
            $processId = [int]$_.Name
            $fdPath = Join-Path $_.FullName "fd"
            if (-not (Test-Path $fdPath)) {
                return
            }
            Get-ChildItem $fdPath -ErrorAction SilentlyContinue | ForEach-Object {
                $target = $_.LinkTarget
                if ($target -match '^socket:\[(\d+)\]$' -and $Inodes.Contains($Matches[1])) {
                    [void]$owners.Add($processId)
                }
            }
        }
    return ,$owners
}

if ($IsWindows) {
    $owners = $workflowPorts |
        ForEach-Object {
            Get-NetTCPConnection -LocalPort $_ -State Listen -ErrorAction SilentlyContinue
        } |
        Select-Object -ExpandProperty OwningProcess -Unique
} else {
    $listeningInodes = Get-LinuxListeningSocketInodes -Ports $workflowPorts
    $owners = if ($null -eq $listeningInodes -or $listeningInodes.Count -eq 0) {
        @()
    } else {
        Get-LinuxSocketOwnerProcessIds -Inodes $listeningInodes
    }
}

foreach ($ownerProcessId in $owners) {
    if ($IsWindows) {
        $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$ownerProcessId"
        if (-not $owner) {
            continue
        }
        if (-not (Test-WindowsRepositoryScopedProcess -ProcessId $ownerProcessId)) {
            throw "Refusing to stop unscoped process $ownerProcessId."
        }
    } elseif (-not (Test-LinuxRepositoryScopedProcess -ProcessId $ownerProcessId)) {
        throw "Refusing to stop unscoped process $ownerProcessId."
    }

    Stop-Process -Id $ownerProcessId -Force
}

$remainingPorts = if ($IsWindows) {
    $workflowPorts | Where-Object {
        Get-NetTCPConnection -LocalPort $_ -State Listen -ErrorAction SilentlyContinue
    }
} else {
    $remainingInodes = Get-LinuxListeningSocketInodes -Ports $workflowPorts
    if ($remainingInodes.Count -gt 0) {
        $workflowPorts
    }
}
if ($remainingPorts) {
    throw "Local workflow cleanup left listening ports: $($remainingPorts -join ', ')."
}

Write-Host "Repository-local Functions, debugger, and storage services are stopped."