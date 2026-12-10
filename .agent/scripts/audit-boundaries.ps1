<#
.SYNOPSIS
    Independent Write Boundary auditor for Cross-Model Orchestration (Phase 4).

.DESCRIPTION
    Compares all modified, created, deleted, and renamed files in `git status --porcelain -uall`
    against the `Write Boundaries` section of `.agent/handoff/SPEC.md`.

    Exit codes:
      0 = All changes strictly inside Allowed to Modify / Create (no violations)
      1 = Spec parsing or Git error
      2 = BOUNDARY VIOLATION (Out-of-Bounds or Forbidden file touched -> Instant Trip Circuit Breaker)
#>
[CmdletBinding()]
param(
    [string]$SpecPath = ".agent/handoff/SPEC.md",
    [switch]$Json
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Hard-protected paths that Codex must NEVER modify regardless of spec content
$AlwaysForbidden = @(
    ".agent/**",
    ".agents/**",
    ".git/**",
    ".env"
)

# Default protected paths unless explicitly whitelisted in Allowed to Modify / Create
$DefaultForbidden = @(
    ".gitignore",
    "requirements.txt",
    "docker-compose.yaml"
)

function Resolve-WorkspaceRoot {
    $gitRoot = (& git rev-parse --show-toplevel 2>$null)
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($gitRoot)) {
        return ($gitRoot.Trim() -replace "/", "\")
    }
    return (Get-Location).Path
}

function Normalize-RepoPath {
    param([string]$PathText)
    $p = $PathText.Trim()
    if ($p.StartsWith('"') -and $p.EndsWith('"') -and $p.Length -ge 2) {
        $p = $p.Substring(1, $p.Length - 2)
        $p = $p -replace '\\"', '"' -replace '\\\\', '\'
    }
    $p = $p -replace "\\", "/"
    $p = $p -replace "^\./", ""
    $p = $p.TrimEnd("/")
    return $p
}

function Convert-GlobToRegex {
    param([string]$GlobPattern)
    $norm = Normalize-RepoPath -PathText $GlobPattern
    $escaped = [regex]::Escape($norm)
    # Handle /**/ (zero or more intermediate directories), trailing /**, **, *, ?
    $escaped = $escaped -replace '\\/\\\*\\\*\\/', '(/|/.+/)'
    $escaped = $escaped -replace '\\/\\\*\\\*$', '(/.*)?'
    $escaped = $escaped -replace '\\\*\\\*', '.*'
    $escaped = $escaped -replace '\\\*', '[^/]*'
    $escaped = $escaped -replace '\\\?', '[^/]'
    return "^$escaped$"
}

function Test-PathMatchesAnyGlob {
    param(
        [string]$RepoPath,
        [string[]]$Patterns
    )
    $norm = Normalize-RepoPath -PathText $RepoPath
    foreach ($pat in $Patterns) {
        if ([string]::IsNullOrWhiteSpace($pat)) { continue }
        $rx = Convert-GlobToRegex -GlobPattern $pat
        if ($norm -match $rx) {
            return $true
        }
    }
    return $false
}

function Parse-WriteBoundaries {
    param([string]$FullSpecPath)
    $content = [System.IO.File]::ReadAllText($FullSpecPath, [System.Text.Encoding]::UTF8)
    $lines = $content -split "`r?`n"

    $inBoundaries = $false
    $mode = ""
    $allowed = New-Object System.Collections.Generic.List[string]
    $forbidden = New-Object System.Collections.Generic.List[string]

    foreach ($raw in $lines) {
        $line = $raw.Trim()
        if (-not $inBoundaries) {
            if ($line -match '^##\s*(?:2\.\s*)?Write Boundaries\b') {
                $inBoundaries = $true
            }
            continue
        }
        if ($line -match '^##\s+') {
            break
        }
        if ($line -match '^###\s+Allowed to Modify') {
            $mode = "allowed"
            continue
        }
        if ($line -match '^###\s+Strictly Read-Only') {
            $mode = "forbidden"
            continue
        }
        if ($line -match '^###\s+') {
            $mode = ""
            continue
        }
        if ($mode -eq "" -or $line -notmatch '^[-*]\s+(.+)$') {
            continue
        }
        $item = $Matches[1].Trim()
        if ($item -match '^`([^`]+)`') {
            $candidate = $Matches[1].Trim()
        } else {
            $candidate = ($item -split '\s+(?:—|--|-|#)\s+')[0].Trim()
            $candidate = $candidate.Trim('`', '"', "'")
        }
        if ([string]::IsNullOrWhiteSpace($candidate) -or $candidate -match '^<.+>$') {
            continue
        }
        $norm = Normalize-RepoPath -PathText $candidate
        if ($mode -eq "allowed") {
            $allowed.Add($norm)
        } elseif ($mode -eq "forbidden") {
            $forbidden.Add($norm)
        }
    }

    return [PSCustomObject]@{
        Allowed   = [string[]]$allowed.ToArray()
        Forbidden = [string[]]$forbidden.ToArray()
    }
}

$workspaceRoot = Resolve-WorkspaceRoot
$fullSpecPath = if ([System.IO.Path]::IsPathRooted($SpecPath)) { $SpecPath } else { Join-Path $workspaceRoot $SpecPath }

if (-not (Test-Path -LiteralPath $fullSpecPath -PathType Leaf)) {
    Write-Error "SPEC file not found: $fullSpecPath"
    exit 1
}

$bounds = Parse-WriteBoundaries -FullSpecPath $fullSpecPath
if ($bounds.Allowed.Count -eq 0) {
    Write-Error "No entries found under '### Allowed to Modify / Create' in $fullSpecPath"
    exit 1
}

$gitLines = & git -C $workspaceRoot status --porcelain -uall 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Error "git status failed: $($gitLines -join '; ')"
    exit 1
}

$changedPaths = New-Object System.Collections.Generic.List[string]
$seen = New-Object 'System.Collections.Generic.HashSet[string]'

foreach ($gl in $gitLines) {
    if ([string]::IsNullOrWhiteSpace($gl) -or $gl.Length -lt 4) { continue }
    $statusCode = $gl.Substring(0, 2)
    $pathPart = $gl.Substring(3).Trim()

    if ($statusCode -match 'R|C' -and $pathPart -match '^(.+?)\s+->\s+(.+)$') {
        $p1 = Normalize-RepoPath -PathText $Matches[1]
        $p2 = Normalize-RepoPath -PathText $Matches[2]
        if ($seen.Add($p1.ToLowerInvariant())) { $changedPaths.Add($p1) }
        if ($seen.Add($p2.ToLowerInvariant())) { $changedPaths.Add($p2) }
    } else {
        $p = Normalize-RepoPath -PathText $pathPart
        if ($seen.Add($p.ToLowerInvariant())) { $changedPaths.Add($p) }
    }
}

$inBounds = New-Object System.Collections.Generic.List[string]
$outOfBounds = New-Object System.Collections.Generic.List[string]
$forbiddenHits = New-Object System.Collections.Generic.List[string]

foreach ($cp in $changedPaths) {
    $isAlwaysForbidden = Test-PathMatchesAnyGlob -RepoPath $cp -Patterns $AlwaysForbidden
    $isExplicitForbidden = Test-PathMatchesAnyGlob -RepoPath $cp -Patterns $bounds.Forbidden
    $isAllowed = Test-PathMatchesAnyGlob -RepoPath $cp -Patterns $bounds.Allowed
    $isDefaultForbidden = Test-PathMatchesAnyGlob -RepoPath $cp -Patterns $DefaultForbidden

    if ($isAlwaysForbidden) {
        $forbiddenHits.Add($cp)
    } elseif ($isExplicitForbidden -and -not $isAllowed) {
        $forbiddenHits.Add($cp)
    } elseif ($isDefaultForbidden -and -not $isAllowed) {
        $forbiddenHits.Add($cp)
    } elseif ($isAllowed) {
        $inBounds.Add($cp)
    } else {
        $outOfBounds.Add($cp)
    }
}

$hasViolation = ($forbiddenHits.Count -gt 0 -or $outOfBounds.Count -gt 0)
$status = if ($hasViolation) { "VIOLATION" } elseif ($changedPaths.Count -eq 0) { "NO_CHANGES" } else { "PASS" }
$exitCode = if ($hasViolation) { 2 } else { 0 }

$report = [PSCustomObject]@{
    status               = $status
    exit_code            = $exitCode
    total_changed_files  = $changedPaths.Count
    in_bounds_files      = [string[]]$inBounds.ToArray()
    out_of_bounds_files  = [string[]]$outOfBounds.ToArray()
    forbidden_violations = [string[]]$forbiddenHits.ToArray()
}

if ($Json) {
    $report | ConvertTo-Json -Depth 4
} else {
    Write-Output "BOUNDARY_AUDIT_STATUS=$($report.status)"
    Write-Output "TOTAL_CHANGED=$($report.total_changed_files) | IN_BOUNDS=$($inBounds.Count) | OUT_OF_BOUNDS=$($outOfBounds.Count) | FORBIDDEN=$($forbiddenHits.Count)"
    if ($inBounds.Count -gt 0) {
        Write-Output ("IN_BOUNDS_LIST=" + ($inBounds.ToArray() -join ", "))
    }
    if ($outOfBounds.Count -gt 0) {
        Write-Output ("OUT_OF_BOUNDS_LIST=" + ($outOfBounds.ToArray() -join ", "))
    }
    if ($forbiddenHits.Count -gt 0) {
        Write-Output ("FORBIDDEN_LIST=" + ($forbiddenHits.ToArray() -join ", "))
    }
}

exit $exitCode
