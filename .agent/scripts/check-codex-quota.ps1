<#
.SYNOPSIS
    Pre-flight monthly quota check and SPEC.md fit estimator for Codex Free on WSL2.

.DESCRIPTION
    Reads the latest local Codex session telemetry (~/.codex/sessions/**/*.jsonl) inside WSL2
    at zero API/quota cost to determine the single remaining monthly usage percentage.
    Estimates whether .agent/handoff/SPEC.md fits within the remaining budget.

    Exit codes:
      0  = PASS (safe to delegate)
      1  = Usage / file / WSL probe error
      10 = HARD_STOP (remaining monthly limit < MinRemainingPct, default 10% -> switch account)
      11 = SOFT_BLOCK (remaining >= 10% but < estimated SPEC consumption -> split SPEC or switch account)
      12 = UNKNOWN_QUOTA (no local telemetry found -> check /status or pass -ManualRemainingPct)
#>
[CmdletBinding()]
param(
    [string]$SpecPath = ".agent/handoff/SPEC.md",
    [string]$WslDistro = "",
    [double]$MinRemainingPct = 10.0,
    [double]$ManualRemainingPct = -1.0,
    [double]$SmallTierPct = 5.0,
    [double]$MediumTierPct = 15.0,
    [double]$LargeTierPct = 28.0,
    [switch]$ForceQuota,
    [switch]$Json
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Resolve-WorkspaceRoot {
    $gitRoot = (& git rev-parse --show-toplevel 2>$null)
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($gitRoot)) {
        return ($gitRoot.Trim() -replace "/", "\")
    }
    return (Get-Location).Path
}

function Extract-MarkdownSection {
    param(
        [string]$Content,
        [string]$HeadingRegex
    )
    $lines = $Content -split "`r?`n"
    $capturing = $false
    $result = New-Object System.Collections.Generic.List[string]
    foreach ($line in $lines) {
        if (-not $capturing) {
            if ($line -match $HeadingRegex) {
                $capturing = $true
            }
            continue
        }
        if ($line -match '^\s*##\s+') {
            break
        }
        $result.Add($line)
    }
    return ($result -join "`n")
}

function Extract-BulletPaths {
    param([string]$SectionText)
    $paths = New-Object System.Collections.Generic.List[string]
    if ([string]::IsNullOrWhiteSpace($SectionText)) {
        return ,$paths.ToArray()
    }
    foreach ($rawLine in ($SectionText -split "`r?`n")) {
        $line = $rawLine.Trim()
        if ($line -notmatch '^\s*[-*]\s+(.+)$') {
            continue
        }
        $item = $Matches[1].Trim()
        if ($item -match '^`([^`]+)`') {
            $candidate = $Matches[1].Trim()
        } else {
            $candidate = ($item -split '\s+(?:—|--|-|#)\s+')[0].Trim()
            $candidate = $candidate.Trim('`', '"', "'")
        }
        if ([string]::IsNullOrWhiteSpace($candidate)) { continue }
        if ($candidate -match '^<.+>$') { continue }
        $candidate = $candidate -replace "\\", "/"
        $candidate = $candidate -replace "^\./", ""
        if (-not [string]::IsNullOrWhiteSpace($candidate)) {
            $paths.Add($candidate)
        }
    }
    return ,$paths.ToArray()
}

function Estimate-SpecCost {
    param(
        [string]$FullSpecPath,
        [string]$WorkspaceRoot
    )
    $specContent = [System.IO.File]::ReadAllText($FullSpecPath, [System.Text.Encoding]::UTF8)
    $specBytes = ([System.Text.Encoding]::UTF8.GetByteCount($specContent))

    $contextSec = Extract-MarkdownSection -Content $specContent -HeadingRegex '^\s*##\s*(?:1\.\s*)?Context Pointers\b'
    $boundariesSec = Extract-MarkdownSection -Content $specContent -HeadingRegex '^\s*##\s*(?:2\.\s*)?Write Boundaries\b'
    $verifySec = Extract-MarkdownSection -Content $specContent -HeadingRegex '^\s*##\s*(?:4\.\s*)?Verification Gate\b'

    $allowedSec = ""
    if (-not [string]::IsNullOrWhiteSpace($boundariesSec)) {
        $bLines = $boundariesSec -split "`r?`n"
        $inAllowed = $false
        $acc = New-Object System.Collections.Generic.List[string]
        foreach ($l in $bLines) {
            if ($l -match '^\s*###\s+Allowed to Modify') {
                $inAllowed = $true
                continue
            }
            if ($inAllowed -and $l -match '^\s*###\s+') {
                break
            }
            if ($inAllowed) { $acc.Add($l) }
        }
        $allowedSec = $acc -join "`n"
    }

    $contextPaths = Extract-BulletPaths -SectionText $contextSec
    $allowedPaths = Extract-BulletPaths -SectionText $allowedSec

    $seen = New-Object 'System.Collections.Generic.HashSet[string]'
    $referencedBytes = 0L
    $existingRefCount = 0

    foreach ($rel in @($contextPaths + $allowedPaths)) {
        if ([string]::IsNullOrWhiteSpace($rel)) { continue }
        if ($rel -match '[\*\?]') { continue }
        if ($seen.Add($rel.ToLowerInvariant())) {
            $abs = Join-Path $WorkspaceRoot ($rel -replace "/", "\")
            if (Test-Path -LiteralPath $abs -PathType Leaf) {
                $fi = Get-Item -LiteralPath $abs
                $referencedBytes += $fi.Length
                $existingRefCount++
            }
        }
    }

    $verifyCmdCount = 0
    $inFence = $false
    foreach ($vl in ($verifySec -split "`r?`n")) {
        $t = $vl.Trim()
        if ($t -match '^```') {
            $inFence = -not $inFence
            continue
        }
        if ($inFence -and -not [string]::IsNullOrWhiteSpace($t) -and -not $t.StartsWith("#")) {
            $verifyCmdCount++
        }
    }

    $totalBytes = $specBytes + $referencedBytes
    # Approximate input tokens (~4 bytes/token) x 4 agentic loop factor (read -> edit -> test -> fix)
    $baseTokens = [math]::Ceiling($totalBytes / 4.0)
    $agenticTokens = $baseTokens * 4
    $writableCount = $allowedPaths.Count

    $tier = "S"
    $estPct = $SmallTierPct
    if ($writableCount -gt 5 -or $baseTokens -gt 35000 -or $verifyCmdCount -gt 4) {
        $tier = "L"
        $estPct = $LargeTierPct
    } elseif ($writableCount -gt 2 -or $baseTokens -gt 15000 -or $verifyCmdCount -gt 2) {
        $tier = "M"
        $estPct = $MediumTierPct
    }

    return [PSCustomObject]@{
        SpecBytes             = $specBytes
        ReferencedFilesFound  = $existingRefCount
        WritableFileCount     = $writableCount
        VerificationCmdCount  = $verifyCmdCount
        BaseTokensEstimate    = $baseTokens
        AgenticTokensEstimate = $agenticTokens
        ComplexityTier        = $tier
        EstimatedQuotaPct     = $estPct
    }
}

function Probe-WslCodexQuota {
    param([string]$Distro)

    $pyScript = @'
import glob, json, os, sys, time
from datetime import datetime, timezone

def parse_resets_at(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            pass
        try:
            dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
            return dt.timestamp()
        except Exception:
            return None
    return None

def extract_single_bucket(rl):
    if not isinstance(rl, dict):
        return None
    plan = rl.get("plan_type") or rl.get("plan")
    # Prefer primary if present and populated, else any non-null bucket dict with used_percent
    candidates = []
    if isinstance(rl.get("primary"), dict) and "used_percent" in rl["primary"]:
        candidates.append(("primary", rl["primary"]))
    for k, v in rl.items():
        if k == "primary":
            continue
        if isinstance(v, dict) and "used_percent" in v and v.get("used_percent") is not None:
            candidates.append((k, v))
    if candidates:
        bname, bucket = candidates[0]
        return {
            "bucket": bname,
            "plan_type": plan,
            "used_percent": bucket.get("used_percent"),
            "resets_at": bucket.get("resets_at"),
            "window_minutes": bucket.get("window_minutes"),
        }
    if "used_percent" in rl and rl.get("used_percent") is not None:
        return {
            "bucket": "monthly",
            "plan_type": plan,
            "used_percent": rl.get("used_percent"),
            "resets_at": rl.get("resets_at"),
            "window_minutes": rl.get("window_minutes"),
        }
    return None

def find_rate_limits(obj):
    if isinstance(obj, dict):
        if "rate_limits" in obj and isinstance(obj["rate_limits"], dict):
            b = extract_single_bucket(obj["rate_limits"])
            if b is not None and b.get("used_percent") is not None:
                return b
        for v in obj.values():
            found = find_rate_limits(v)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = find_rate_limits(item)
            if found is not None:
                return found
    return None

sessions_root = os.path.expanduser("~/.codex/sessions")
files = []
if os.path.isdir(sessions_root):
    for root, _, names in os.walk(sessions_root):
        for n in names:
            if n.endswith(".jsonl"):
                p = os.path.join(root, n)
                try:
                    files.append((os.path.getmtime(p), p))
                except OSError:
                    pass
files.sort(reverse=True)

now = time.time()
result = {"status": "UNKNOWN", "reason": "No ~/.codex/sessions/*.jsonl rate_limits telemetry found."}

for mtime, path in files[:25]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except OSError:
        continue
    for line in reversed(lines):
        if "rate_limits" not in line:
            continue
        try:
            data = json.loads(line)
        except Exception:
            continue
        bucket = find_rate_limits(data)
        if bucket is not None:
            used = float(bucket["used_percent"])
            resets_epoch = parse_resets_at(bucket.get("resets_at"))
            reset_elapsed = False
            if resets_epoch is not None and now >= resets_epoch:
                remaining = 100.0
                reset_elapsed = True
            else:
                remaining = round(max(0.0, 100.0 - used), 2)
            resets_iso = None
            if resets_epoch is not None:
                resets_iso = datetime.fromtimestamp(resets_epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            result = {
                "status": "OK",
                "source": "wsl_session_log",
                "session_file": os.path.basename(path),
                "plan_type": bucket.get("plan_type"),
                "bucket": bucket.get("bucket"),
                "used_percent": round(used, 2),
                "remaining_percent": remaining,
                "reset_elapsed": reset_elapsed,
                "resets_at_utc": resets_iso,
            }
            print(json.dumps(result))
            sys.exit(0)

print(json.dumps(result))
'@

    $wslArgs = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($Distro)) {
        $wslArgs.Add("-d")
        $wslArgs.Add($Distro)
    }
    $wslArgs.Add("--")
    $wslArgs.Add("python3")
    $wslArgs.Add("-")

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
        $sw.Write(($pyScript -replace "`r`n", "`n"))
        $sw.Flush()
        $sw.Close()

        $stdout = $proc.StandardOutput.ReadToEnd()
        $stderr = $proc.StandardError.ReadToEnd()
        $finished = $proc.WaitForExit(15000)
        if (-not $finished) {
            try { $proc.Kill() } catch {}
            return [PSCustomObject]@{
                status = "PROBE_ERROR"
                reason = "WSL quota probe timed out after 15s."
            }
        }
        if ($proc.ExitCode -ne 0) {
            $errText = ($stderr + " " + $stdout).Trim() -replace "\0", ""
            return [PSCustomObject]@{
                status = "PROBE_ERROR"
                reason = "WSL exited with code $($proc.ExitCode): $errText"
            }
        }
        $cleanOut = ($stdout -replace "\0", "").Trim()
        if ([string]::IsNullOrWhiteSpace($cleanOut)) {
            return [PSCustomObject]@{
                status = "UNKNOWN"
                reason = "Empty output from WSL quota probe."
            }
        }
        return ($cleanOut | ConvertFrom-Json)
    } catch {
        return [PSCustomObject]@{
            status = "PROBE_ERROR"
            reason = $_.Exception.Message
        }
    } finally {
        $proc.Dispose()
    }
}

$workspaceRoot = Resolve-WorkspaceRoot
$fullSpecPath = if ([System.IO.Path]::IsPathRooted($SpecPath)) { $SpecPath } else { Join-Path $workspaceRoot $SpecPath }

if (-not (Test-Path -LiteralPath $fullSpecPath -PathType Leaf)) {
    Write-Error "SPEC file not found: $fullSpecPath"
    exit 1
}

$estimate = Estimate-SpecCost -FullSpecPath $fullSpecPath -WorkspaceRoot $workspaceRoot

$quota = $null
if ($ManualRemainingPct -ge 0.0) {
    $clamped = [math]::Min(100.0, [math]::Max(0.0, $ManualRemainingPct))
    $quota = [PSCustomObject]@{
        status            = "OK"
        source            = "manual_override"
        session_file      = "N/A"
        plan_type         = "free"
        bucket            = "monthly"
        used_percent      = [math]::Round(100.0 - $clamped, 2)
        remaining_percent = [math]::Round($clamped, 2)
        reset_elapsed     = $false
        resets_at_utc     = "manual"
    }
} else {
    $quota = Probe-WslCodexQuota -Distro $WslDistro
}

$decision = "PASS"
$exitCode = 0
$actionMessage = "Monthly quota is sufficient for SPEC.md. Safe to proceed."

if ($quota.status -eq "OK") {
    $rem = [double]$quota.remaining_percent
    if ($rem -lt $MinRemainingPct) {
        $decision = "HARD_STOP_LOW_QUOTA"
        $exitCode = 10
        $actionMessage = "HARD STOP: Codex Free monthly limit remaining is $rem% (< $MinRemainingPct%). Please switch to a fresh Codex account in WSL2 ('wsl codex logout' then 'wsl codex login') before delegating."
    } elseif ($rem -lt $estimate.EstimatedQuotaPct -and -not $ForceQuota) {
        $decision = "SOFT_BLOCK_SPEC_TOO_LARGE"
        $exitCode = 11
        $actionMessage = "WARNING: Remaining monthly limit ($rem%) is below estimated SPEC consumption ($($estimate.EstimatedQuotaPct)%, Tier $($estimate.ComplexityTier)). Split SPEC.md into smaller tasks, switch account, or re-run with -ForceQuota."
    } elseif ($rem -lt $estimate.EstimatedQuotaPct -and $ForceQuota) {
        $decision = "PASS_FORCED"
        $exitCode = 0
        $actionMessage = "Proceeding via -ForceQuota override (remaining $rem% vs estimated $($estimate.EstimatedQuotaPct)%)."
    }
} elseif ($quota.status -eq "UNKNOWN") {
    if ($ForceQuota) {
        $decision = "PASS_FORCED_UNKNOWN"
        $exitCode = 0
        $actionMessage = "Quota telemetry unknown; proceeding via -ForceQuota."
    } else {
        $decision = "UNKNOWN_QUOTA"
        $exitCode = 12
        $actionMessage = "No local Codex session telemetry found in WSL2 (~/.codex/sessions). Check '/status' inside codex or https://chatgpt.com/codex/settings/usage, then re-run with -ManualRemainingPct <pct> (or -ForceQuota)."
    }
} else {
    $decision = "PROBE_ERROR"
    $exitCode = 1
    $actionMessage = "Failed to probe WSL2 Codex quota: $($quota.reason)"
}

$report = [PSCustomObject]@{
    decision              = $decision
    exit_code             = $exitCode
    quota_status          = $quota.status
    quota_source          = if ($quota.PSObject.Properties["source"]) { $quota.source } else { "none" }
    remaining_pct         = if ($quota.PSObject.Properties["remaining_percent"]) { $quota.remaining_percent } else { $null }
    resets_at_utc         = if ($quota.PSObject.Properties["resets_at_utc"]) { $quota.resets_at_utc } else { $null }
    min_required_pct      = $MinRemainingPct
    spec_tier             = $estimate.ComplexityTier
    estimated_spec_pct    = $estimate.EstimatedQuotaPct
    base_tokens_est       = $estimate.BaseTokensEstimate
    writable_files        = $estimate.WritableFileCount
    verification_cmds     = $estimate.VerificationCmdCount
    message               = $actionMessage
}

if ($Json) {
    $report | ConvertTo-Json -Depth 4
} else {
    Write-Output "QUOTA_DECISION=$($report.decision)"
    Write-Output "REMAINING_MONTHLY_PCT=$($report.remaining_pct) (threshold: >=$($report.min_required_pct)%, source: $($report.quota_source), resets: $($report.resets_at_utc))"
    Write-Output "SPEC_ESTIMATE=Tier $($report.spec_tier) (~$($report.estimated_spec_pct)% monthly budget | ~$($report.base_tokens_est) base tokens | $($report.writable_files) writable files | $($report.verification_cmds) verify cmds)"
    Write-Output "ACTION=$($report.message)"
}

exit $exitCode
