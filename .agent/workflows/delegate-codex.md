---
description: Delegate an isolated coding task to OpenAI Codex CLI on WSL2 using File-based Artifact Handoff with monthly quota pre-check, Write Boundaries audit, and Circuit Breakers.
---

# Workflow: `/delegate-codex` (Cross-Model Orchestration)

> **Governance:** Follow `.agent/rules/cross-model-orchestration.md` strictly throughout all 4 phases. Gemini holds architectural authority and NEVER directly edits files delegated to Codex while an active delegation cycle is open.

---

## Phase 1: Architecture Scoping & Contract Authoring (Gemini)

1. Analyze the user's request and identify the minimal set of files needed for context vs. modification.
2. Author `.agent/handoff/SPEC.md` following `.agent/handoff/SPEC.template.md` with **all 4 mandatory sections**:
   - `## 1. Context Pointers`
   - `## 2. Write Boundaries` (`### Allowed to Modify / Create` + `### Strictly Read-Only / Forbidden`)
   - `## 3. Technical Contract` (including `### Architecture & Extensibility Standards`)
   - `## 4. Verification Gate` (explicit `ruff check` and `pytest` commands)
3. Ensure `Write Boundaries -> Allowed to Modify / Create` is narrowly scoped to the task **while still permitting clean module decomposition** (e.g., package folders/submodules instead of forcing monolithic single-file edits), keeping `SPEC.md` within Codex Free's monthly quota budget.

---

## Phase 2: Pre-Flight & Monthly Quota Gate

Before handing off write ownership to Codex, verify **all 3 prerequisites**:

1. **Git Clean Baseline:**
   ```powershell
   git status --porcelain
   ```
   - If the output is non-empty, **STOP** and ask the user to commit a checkpoint or run `git stash push -u` first. Never audit Codex's `git diff` on top of unrelated dirty changes.
2. **Codex Free Monthly Quota & Spec Fit Check (Zero-Cost Probe on WSL2):**
   *(Requires WSL2 access — run outside sandbox if `wsl.exe` returns `Wsl/E_ACCESSDENIED`.)*
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\.agent\scripts\check-codex-quota.ps1
   ```
   - **Exit `10` (`HARD_STOP_LOW_QUOTA`, remaining `< 10%`):** **STOP IMMEDIATELY.** Report the remaining percentage + reset date and remind the user to switch to a fresh Codex account in WSL2 (`wsl codex logout` then `wsl codex login`) before re-running `/delegate-codex`.
   - **Exit `11` (`SOFT_BLOCK_SPEC_TOO_LARGE`):** Pause and advise the user to either split `SPEC.md`, switch accounts, or explicitly approve `-ForceQuota`.
   - **Exit `12` (`UNKNOWN_QUOTA`):** Inform the user that no local session rollout file was found in `~/.codex/sessions/`; ask them to check `/status` in `codex` (or `https://chatgpt.com/codex/settings/usage`) and provide `-ManualRemainingPct <number>` (or approve `-ForceQuota`).
   - **Exit `0` (`PASS`):** Safe to proceed to Phase 3.

---

## Phase 3: Isolated Codex Worker Execution (WSL2)

Hand off the Write Token to Codex inside WSL2 via the hardened wrapper (enforces `--sandbox workspace-write`, UTF-8 log streaming to `.agent/handoff/execution.log`, and dual-layer Hard Timeout defaulting to `300s`):

*(Note: Because `wsl.exe` + OpenAI API require host WSL/network access, run this single command outside the sandbox if sandboxed execution blocks WSL.)*

- **Initial attempt for a new task** (resets attempt counter to `1`):
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\.agent\scripts\run-codex-worker.ps1 -ResetAttempt -TimeoutSeconds 300 -MaxRetries 1
  ```
- **Retry attempt** (increments attempt counter and enforces hard cap):
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\.agent\scripts\run-codex-worker.ps1 -TimeoutSeconds 300 -MaxRetries 1
  ```
- *(Optional flags: `-WslDistro "<name>"`, `-ManualRemainingPct <pct>`, `-ForceQuota`, `-MaxRetries 2`.)*

### Immediate Exit Code Triage (Context Window Protection)
- **Exit `124` (`TIMEOUT_EXCEEDED`) or Exit `1` (`PREFLIGHT_FAILED_WSL`) or Exit `10`/`11`/`12`/`13`:**
  - **Instant Trip Circuit Breaker — DO NOT RETRY.**
  - Read at most the last 60 lines of `.agent/handoff/execution.log` (`Get-Content .agent/handoff/execution.log -Tail 60`) and escalate directly to the user.
- **Exit `0` (`CODEX_COMPLETED`):**
  - Read **only** `.agent/handoff/last-message.md` (do NOT read full `execution.log`), then proceed to Phase 4.
- **Other Non-Zero Exit (`CODEX_FAILED`):**
  - Read **only** the last 60 lines of `.agent/handoff/execution.log` (`Get-Content .agent/handoff/execution.log -Tail 60`), then proceed to Phase 4 audit before deciding retry vs. escalate.

---

## Phase 4: Independent Post-Verification & Circuit Breakers (Gemini)

1. **Automated Write Boundary Audit:**
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\.agent\scripts\audit-boundaries.ps1
   ```
   - If exit code is **`2` (`VIOLATION`)**: **Instant Trip Circuit Breaker!** Do NOT retry and do NOT accept. Report exact `OUT_OF_BOUNDS_LIST` / `FORBIDDEN_LIST` to the user and propose rollback commands.
2. **Independent Diff & Full-File Architectural Inspection (Gemini Reviewer Role):**
   ```powershell
   git diff --stat
   git diff
   ```
   - Read every newly created file **in full** and inspect modified files with surrounding context.
   - Verify every hunk against `## 3. Technical Contract` (types, edge cases, exception handling, no unintended side effects).
   - **Apply the Section 6 Architectural & Maintainability Rubric** from `.agent/rules/cross-model-orchestration.md`: verify clear separation of concerns, clean system cohesion, **Next-Feature extensibility**, authentic tests, and **zero "pass-test-only" shortcuts** (hardcoded test branches, duplicated logic, `if/elif` sprawl, swallowed exceptions, or monolithic dumps).
3. **Independent Global Verification Gate (Never trust Worker self-report):**
   - Run the `ruff check` and `pytest` commands from `## 4. Verification Gate` (plus any global regression suite relevant to the changed module) directly as Gemini.
4. **Final Decision:**
   - **All Checks & Architectural Review PASS:** Mark delegation `ACCEPTED`, summarize modified files, architectural review verdict, diff highlights, and verification outputs for the user.
   - **Contract, Test, or Architectural Review FAIL & Retry Budget Remaining (`attempt < MaxRetries + 1`):**
     - Append a concise `## 5. Retry Delta (Attempt N)` to `.agent/handoff/SPEC.md` describing the root cause (including structural/maintainability defects and exact target design, no raw log dumps).
     - Re-run Phase 2 Quota Check + Phase 3 (without `-ResetAttempt`).
   - **Contract/Test/Architecture FAIL & Retry Budget Exhausted (or Instant Trip):**
     - **STOP delegating.** Emit a concise **Escalation Report** to the user with: (1) status & attempt count, (2) `git status --short`, (3) condensed error excerpt, and (4) recommended next actions (rollback / split SPEC / switch Codex account / manual fix).
