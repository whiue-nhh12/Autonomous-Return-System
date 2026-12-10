<#
.SYNOPSIS
    Isolated WSL2 runner for OpenAI Codex CLI under File-based Artifact Handoff.

.DESCRIPTION
    Enforces Phase 2 (Pre-Flight + Quota Gate + Retry Cap) and Phase 3 (Isolated Codex Execution
    inside WSL2 with --sandbox workspace-write, UTF-8 execution.log streaming, and dual-layer
    Hard Timeout). Prints only a compact summary to stdout so Gemini's context window stays clean.

    Exit codes:
      0   = Codex exited cleanly (still requires Phase 4 independent audit!)
      1   = Pre-flight / validation / WSL infrastructure error
      10  = HARD_STOP from quota check (remaining monthly limit < 10%)
      11  = SOFT_BLOCK from quota check (remaining < estimated SPEC consumption)
      12  = UNKNOWN_QUOTA from quota check
      13  = Circuit Breaker retry cap reached
      124 = HARD TIMEOUT exceeded (process tree killed)
      *   = Codex non-zero exit code
#>
[CmdletBinding()]
param(
    [string]$SpecPath = ".agent/handoff/SPEC.md",
    [string]$LogPath = ".agent/handoff/execution.log",
    [string]$LastMessagePath = ".agent/handoff/last-message.md",
    [string]$StatePath = ".agent/handoff/handoff-state.json",
    [string]$WslDistro = "",
    [int]$TimeoutSeconds = 300,
    [int]$MaxRetries = 1,
    [double]$MinRemainingPct = 10.0,
    [double]$ManualRemainingPct = -1.0,
    [string[]]$CodexExtraArgs = @(),
    [switch]$ResetAttempt,
    [switch]$SkipGitCleanCheck,
    [switch]$SkipQuotaCheck,
    [switch]$ForceQuota,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Absolute circuit breaker ceiling: never allow more than 2 retries (3 total attempts)
if ($MaxRetries -lt 0) { $MaxRetries = 0 }
if ($MaxRetries -gt 2) {
    Write-Error "CIRCUIT_BREAKER: MaxRetries cannot exceed hard ceiling of 2 (requested: $MaxRetries)."
    exit 1
}
$MaxAttempts = $MaxRetries + 1

function Resolve-WorkspaceRoot {
    $gitRoot = (& git rev-parse --show-toplevel 2>$null)
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($gitRoot)) {
        return ($gitRoot.Trim() -replace "/", "\")
    }
    return (Get-Location).Path
}

function Write-Utf8NoBom {
    param(
        [string]$Path,
        [string]$Content,
        [switch]$Append
    )
    $parent = Split-Path -Parent $Path
    if (-not [string]::IsNullOrWhiteSpace($parent) -and -not (Test-Path -LiteralPath $parent)) {
        [void](New-Item -ItemType Directory -Path $parent -Force)
    }
    $enc = New-Object System.Text.UTF8Encoding($false)
    if ($Append) {
        [System.IO.File]::AppendAllText($Path, $Content, $enc)
    } else {
        [System.IO.File]::WriteAllText($Path, $Content, $enc)
    }
}

function Validate-SpecContract {
    param([string]$FullSpecPath)
    if (-not (Test-Path -LiteralPath $FullSpecPath -PathType Leaf)) {
        throw "Missing SPEC file: $FullSpecPath"
    }
    $text = [System.IO.File]::ReadAllText($FullSpecPath, [System.Text.Encoding]::UTF8)
    $required = @(
        @{ Name = "Context Pointers";   Regex = '(?m)^\s*##\s*(?:1\.\s*)?Context Pointers\b' },
        @{ Name = "Write Boundaries";   Regex = '(?m)^\s*##\s*(?:2\.\s*)?Write Boundaries\b' },
        @{ Name = "Technical Contract"; Regex = '(?m)^\s*##\s*(?:3\.\s*)?Technical Contract\b' },
        @{ Name = "Verification Gate";  Regex = '(?m)^\s*##\s*(?:4\.\s*)?Verification Gate\b' }
    )
    $missing = New-Object System.Collections.Generic.List[string]
    foreach ($req in $required) {
        if ($text -notmatch $req.Regex) {
            $missing.Add($req.Name)
        }
    }
    if ($missing.Count -gt 0) {
        throw ("SPEC.md is missing mandatory section(s): " + ($missing.ToArray() -join ", "))
    }
    if ($text -notmatch '(?m)^\s*###\s+Allowed to Modify') {
        throw "SPEC.md Write Boundaries must contain '### Allowed to Modify / Create'."
    }
}

function Convert-WinPathToWslFallback {
    param([string]$WinPath)
    if ($WinPath -match '^([A-Za-z]):[\\/](.*)$') {
        $drive = $Matches[1].ToLowerInvariant()
        $rest = $Matches[2] -replace "\\", "/"
        return "/mnt/$drive/$rest"
    }
    return ($WinPath -replace "\\", "/")
}

function Invoke-WslShortCommand {
    param(
        [string]$Distro,
        [string]$BashScript,
        [int]$WaitMs = 15000
    )
    $wslArgs = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($Distro)) {
        $wslArgs.Add("-d")
        $wslArgs.Add($Distro)
    }
    $wslArgs.Add("--")
    $wslArgs.Add("bash")
    $wslArgs.Add("-s")

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "wsl.exe"
    $psi.Arguments = ($wslArgs.ToArray() -join " ")
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    try {
        [void]$proc.Start()
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        $sw = New-Object System.IO.StreamWriter($proc.StandardInput.BaseStream, $utf8NoBom)
        $sw.Write(($BashScript -replace "`r`n", "`n"))
        $sw.Flush()
        $sw.Close()

        $stdout = ($proc.StandardOutput.ReadToEnd() -replace "\0", "").Trim()
        $stderr = ($proc.StandardError.ReadToEnd() -replace "\0", "").Trim()
        if (-not $proc.WaitForExit($WaitMs)) {
            try { $proc.Kill() } catch {}
            return [PSCustomObject]@{ ExitCode = 124; Stdout = $stdout; Stderr = "WSL command timed out" }
        }
        return [PSCustomObject]@{ ExitCode = $proc.ExitCode; Stdout = $stdout; Stderr = $stderr }
    } finally {
        $proc.Dispose()
    }
}

$workspaceRoot = Resolve-WorkspaceRoot
$fullSpecPath = if ([System.IO.Path]::IsPathRooted($SpecPath)) { $SpecPath } else { Join-Path $workspaceRoot $SpecPath }
$fullLogPath = if ([System.IO.Path]::IsPathRooted($LogPath)) { $LogPath } else { Join-Path $workspaceRoot $LogPath }
$fullLastMsgPath = if ([System.IO.Path]::IsPathRooted($LastMessagePath)) { $LastMessagePath } else { Join-Path $workspaceRoot $LastMessagePath }
$fullStatePath = if ([System.IO.Path]::IsPathRooted($StatePath)) { $StatePath } else { Join-Path $workspaceRoot $StatePath }

# 1. Validate SPEC.md 4 mandatory sections
try {
    Validate-SpecContract -FullSpecPath $fullSpecPath
} catch {
    Write-Output "STATUS=PREFLIGHT_FAILED"
    Write-Output "REASON=$($_.Exception.Message)"
    exit 1
}

# 2. Enforce Circuit Breaker retry cap via handoff-state.json
$attempt = 1
if (-not $ResetAttempt -and (Test-Path -LiteralPath $fullStatePath -PathType Leaf)) {
    try {
        $prevState = ([System.IO.File]::ReadAllText($fullStatePath, [System.Text.Encoding]::UTF8) | ConvertFrom-Json)
        if ($prevState.PSObject.Properties["attempt"]) {
            $attempt = ([int]$prevState.attempt) + 1
        }
    } catch {
        $attempt = 1
    }
}

if ($attempt -gt $MaxAttempts) {
    Write-Output "STATUS=CIRCUIT_BREAKER_TRIPPED"
    Write-Output "ATTEMPT=$attempt/$MaxAttempts (MaxRetries=$MaxRetries)"
    Write-Output "REASON=Retry budget exhausted. Stop delegating and escalate to user (or start a new task with -ResetAttempt)."
    exit 13
}

# 3. Pre-flight Git Clean Gate
$dirtyLines = @(& git -C $workspaceRoot status --porcelain 2>&1)
if ($LASTEXITCODE -ne 0) {
    Write-Output "STATUS=PREFLIGHT_FAILED"
    Write-Output "REASON=git status failed: $($dirtyLines -join '; ')"
    exit 1
}
$dirtyCount = @($dirtyLines | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }).Count
if ($dirtyCount -gt 0 -and -not $SkipGitCleanCheck) {
    Write-Output "STATUS=PREFLIGHT_BLOCKED_DIRTY_GIT"
    Write-Output "DIRTY_ENTRIES=$dirtyCount"
    Write-Output "REASON=Working tree is not clean. Commit a checkpoint or run 'git stash push -u' before handing off write ownership to Codex."
    exit 1
}

$baselineHead = (& git -C $workspaceRoot rev-parse --short HEAD 2>$null)
if ($LASTEXITCODE -ne 0) { $baselineHead = "UNKNOWN" } else { $baselineHead = $baselineHead.Trim() }

# 4. Pre-flight Codex Free Monthly Quota Check (unless skipped)
$quotaScript = Join-Path $workspaceRoot ".agent\scripts\check-codex-quota.ps1"
if (-not $SkipQuotaCheck -and (Test-Path -LiteralPath $quotaScript -PathType Leaf)) {
    $qArgs = @{
        SpecPath        = $fullSpecPath
        MinRemainingPct = $MinRemainingPct
    }
    if (-not [string]::IsNullOrWhiteSpace($WslDistro)) { $qArgs["WslDistro"] = $WslDistro }
    if ($ManualRemainingPct -ge 0.0) { $qArgs["ManualRemainingPct"] = $ManualRemainingPct }
    if ($ForceQuota) { $qArgs["ForceQuota"] = $true }

    & $quotaScript @qArgs
    $qExit = $LASTEXITCODE
    if ($qExit -ne 0) {
        Write-Output "STATUS=PREFLIGHT_BLOCKED_QUOTA"
        Write-Output "QUOTA_EXIT_CODE=$qExit"
        exit $qExit
    }
}

# 5. Resolve WSL2 workspace path and verify `codex --version`
$wslWorkspace = Convert-WinPathToWslFallback -WinPath $workspaceRoot
$codexVersion = "DRY_RUN"

if (-not $DryRun) {
    $escapedWin = $workspaceRoot.Replace("'", "'\''")
    $probeBash = @"
set -euo pipefail
export PATH="`$HOME/.local/bin:`$HOME/.npm-global/bin:/usr/local/bin:`$PATH"
command -v codex >/dev/null 2>&1 || { echo 'CODEX_NOT_FOUND_IN_WSL' >&2; exit 127; }
codex --version
wslpath -a '$escapedWin'
"@
    $probe = Invoke-WslShortCommand -Distro $WslDistro -BashScript $probeBash -WaitMs 15000
    if ($probe.ExitCode -ne 0) {
        Write-Output "STATUS=PREFLIGHT_FAILED_WSL"
        Write-Output "EXIT_CODE=$($probe.ExitCode)"
        Write-Output "REASON=$($probe.Stderr) $($probe.Stdout)"
        exit 1
    }
    $probeLines = @($probe.Stdout -split "`r?`n" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    if ($probeLines.Count -ge 2) {
        $codexVersion = $probeLines[0].Trim()
        $wslWorkspace = $probeLines[$probeLines.Count - 1].Trim()
    }
}

# Build relative POSIX paths from workspace root
$relSpec = ".agent/handoff/SPEC.md"
$relLog = ".agent/handoff/execution.log"
$relLastMsg = ".agent/handoff/last-message.md"
$wslLogPath = "$wslWorkspace/$relLog"
$wslLastMsgPath = "$wslWorkspace/$relLastMsg"

$workerPrompt = "Read $relSpec strictly. Respect Write Boundaries (modify ONLY files under Allowed to Modify / Create and NEVER touch Forbidden paths), implement the Technical Contract, run all commands in Verification Gate, and summarize results concisely."

$extraArgsBash = ""
if ($CodexExtraArgs.Count -gt 0) {
    $quotedExtra = $CodexExtraArgs | ForEach-Object { "'" + ($_.Replace("'", "'\''")) + "'" }
    $extraArgsBash = " " + ($quotedExtra -join " ")
}

$startUtc = [DateTime]::UtcNow
$stateObj = [PSCustomObject]@{
    status          = if ($DryRun) { "DRY_RUN" } else { "CODEX_EXECUTING" }
    attempt         = $attempt
    max_attempts    = $MaxAttempts
    baseline_commit = $baselineHead
    codex_version   = $codexVersion
    wsl_workspace   = $wslWorkspace
    timeout_seconds = $TimeoutSeconds
    started_at_utc  = $startUtc.ToString("yyyy-MM-ddTHH:mm:ssZ")
    exit_code       = $null
}

if ($DryRun) {
    Write-Output "STATUS=DRY_RUN_OK"
    Write-Output "ATTEMPT=$attempt/$MaxAttempts"
    Write-Output "BASELINE_COMMIT=$baselineHead"
    Write-Output "WSL_WORKSPACE=$wslWorkspace"
    Write-Output "TIMEOUT_SECONDS=$TimeoutSeconds"
    exit 0
}

Write-Utf8NoBom -Path $fullStatePath -Content ($stateObj | ConvertTo-Json -Depth 4)

# Initialize UTF-8 (no BOM) execution.log header and clear stale last-message.md
if (Test-Path -LiteralPath $fullLastMsgPath -PathType Leaf) {
    Remove-Item -LiteralPath $fullLastMsgPath -Force
}
$logHeader = @"
================================================================================
CROSS-MODEL HANDOFF EXECUTION LOG
Timestamp (UTC) : $($startUtc.ToString("yyyy-MM-dd HH:mm:ss"))
Attempt         : $attempt / $MaxAttempts
Baseline Commit : $baselineHead
Codex Version   : $codexVersion
WSL Workspace   : $wslWorkspace
Timeout Seconds : $TimeoutSeconds
================================================================================

"@
Write-Utf8NoBom -Path $fullLogPath -Content $logHeader

# 6. Execute Codex inside WSL2 with dual-layer Hard Timeout + direct UTF-8 log streaming
$escWslDir = $wslWorkspace.Replace("'", "'\''")
$escWslLog = $wslLogPath.Replace("'", "'\''")
$escWslLast = $wslLastMsgPath.Replace("'", "'\''")
$escPrompt = $workerPrompt.Replace("'", "'\''")

$execBash = @"
set -o pipefail
export PATH="`$HOME/.local/bin:`$HOME/.npm-global/bin:/usr/local/bin:`$PATH"
cd '$escWslDir' || exit 1
timeout -k 10s $TimeoutSeconds codex exec --sandbox workspace-write -o '$escWslLast'$extraArgsBash '$escPrompt' >> '$escWslLog' 2>&1
exit `$?
"@

$wslArgs = New-Object System.Collections.Generic.List[string]
if (-not [string]::IsNullOrWhiteSpace($WslDistro)) {
    $wslArgs.Add("-d")
    $wslArgs.Add($WslDistro)
}
$wslArgs.Add("--")
$wslArgs.Add("bash")
$wslArgs.Add("-s")

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = "wsl.exe"
$psi.Arguments = ($wslArgs.ToArray() -join " ")
$psi.RedirectStandardInput = $true
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true

$proc = New-Object System.Diagnostics.Process
$proc.StartInfo = $psi
$exitCode = 1
$timedOut = $false
$harnessOut = ""
$harnessErr = ""

try {
    [void]$proc.Start()
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $sw = New-Object System.IO.StreamWriter($proc.StandardInput.BaseStream, $utf8NoBom)
    $sw.Write(($execBash -replace "`r`n", "`n"))
    $sw.Flush()
    $sw.Close()

    # Outer Windows timeout buffer (+15s over inner GNU timeout so Linux kills cleanly first)
    $outerTimeoutMs = ($TimeoutSeconds + 15) * 1000
    $exited = $proc.WaitForExit($outerTimeoutMs)
    if (-not $exited) {
        $timedOut = $true
        & taskkill /PID $proc.Id /T /F 2>$null | Out-Null
        $exitCode = 124
    } else {
        $exitCode = $proc.ExitCode
        if ($exitCode -eq 124) { $timedOut = $true }
        $harnessOut = ($proc.StandardOutput.ReadToEnd() -replace "\0", "").Trim()
        $harnessErr = ($proc.StandardError.ReadToEnd() -replace "\0", "").Trim()
    }
} finally {
    $proc.Dispose()
}

$endUtc = [DateTime]::UtcNow
$durationSec = [math]::Round(($endUtc - $startUtc).TotalSeconds, 1)

if (-not [string]::IsNullOrWhiteSpace($harnessOut) -or -not [string]::IsNullOrWhiteSpace($harnessErr)) {
    $harnessBlock = "`n--- WSL HARNESS OUTPUT ---`n$harnessOut`n$harnessErr`n"
    Write-Utf8NoBom -Path $fullLogPath -Content $harnessBlock -Append
}

$statusLabel = if ($timedOut) { "TIMEOUT_EXCEEDED" } elseif ($exitCode -eq 0) { "CODEX_COMPLETED" } else { "CODEX_FAILED" }
$logFooter = @"

================================================================================
STATUS          : $statusLabel
EXIT_CODE       : $exitCode
DURATION_SEC    : $durationSec
FINISHED_UTC    : $($endUtc.ToString("yyyy-MM-dd HH:mm:ss"))
================================================================================
"@
Write-Utf8NoBom -Path $fullLogPath -Content $logFooter -Append

# Update handoff-state.json
$stateObj.status = $statusLabel
$stateObj.exit_code = $exitCode
$stateObj | Add-Member -NotePropertyName "duration_sec" -NotePropertyValue $durationSec -Force
$stateObj | Add-Member -NotePropertyName "finished_at_utc" -NotePropertyValue $endUtc.ToString("yyyy-MM-ddTHH:mm:ssZ") -Force
Write-Utf8NoBom -Path $fullStatePath -Content ($stateObj | ConvertTo-Json -Depth 4)

# Gather tiny summary for Gemini (never dump full execution.log)
$logLines = (Get-Content -LiteralPath $fullLogPath | Measure-Object -Line).Lines
$postChanged = @(& git -C $workspaceRoot status --porcelain 2>$null | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }).Count

Write-Output "STATUS=$statusLabel"
Write-Output "EXIT_CODE=$exitCode"
Write-Output "ATTEMPT=$attempt/$MaxAttempts"
Write-Output "DURATION_SEC=$durationSec"
Write-Output "LOG_LINES=$logLines (path: .agent/handoff/execution.log)"
Write-Output "CHANGED_FILES_COUNT=$postChanged"

exit $exitCode
