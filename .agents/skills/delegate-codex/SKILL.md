---
name: delegate-codex
description: >-
  Delegate an isolated implementation task from Gemini (Orchestrator) to OpenAI Codex CLI
  running on WSL2 via File-based Artifact Handoff (.agent/handoff/SPEC.md), enforcing
  Strict Turn-Taking, Codex Free monthly quota pre-check (<10% account-switch alert),
  ruff/pytest Verification Gate, independent git diff audit, and Circuit Breakers.
---

# `/delegate-codex` — Cross-Model Orchestration Skill

Use this skill whenever the user invokes `/delegate-codex` or asks Gemini to delegate an isolated coding task to OpenAI Codex CLI on WSL2.

> **Source of Truth:** Follow `.agent/rules/cross-model-orchestration.md` strictly. This skill mirrors `.agent/workflows/delegate-codex.md` for native Antigravity slash-command discovery.

---

## Mandatory 4-Phase Execution Protocol

### Phase 1: Architecture Scoping & `SPEC.md` Authoring (Gemini)
1. Inspect relevant codebase files and isolate the minimal write surface.
2. Write `.agent/handoff/SPEC.md` using `.agent/handoff/SPEC.template.md` with **all 4 mandatory sections**:
   - `## 1. Context Pointers`
   - `## 2. Write Boundaries` (`### Allowed to Modify / Create` and `### Strictly Read-Only / Forbidden`)
   - `## 3. Technical Contract` (including `### Architecture & Extensibility Standards`)
   - `## 4. Verification Gate` (`ruff check` and `pytest` commands)
3. **Strict Turn-Taking:** Once `SPEC.md` is finalized for delegation, Gemini **MUST NOT** directly edit files listed in `Allowed to Modify / Create` until the delegation cycle ends (`ACCEPTED` or `ESCALATED`).

### Phase 2: Pre-Flight & Codex Free Monthly Quota Gate
1. **Clean Git Baseline:** Run `git status --porcelain`. If the working tree is dirty, **STOP** and ask the user to commit a checkpoint or `git stash push -u` before handing off write ownership.
2. **Monthly Quota & Spec Fit Check (WSL2 Zero-Cost Probe):**
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\.agent\scripts\check-codex-quota.ps1
   ```
   *(If sandboxed execution returns `Wsl/E_ACCESSDENIED`, run this command with elevated/unsandboxed execution.)*
   - **Exit `10` (`< 10%` remaining):** **HARD STOP.** Report remaining monthly percentage + reset date and instruct the user to switch to a fresh Codex account (`wsl codex logout` -> `wsl codex login`).
   - **Exit `11` (`>= 10%` but `< estimated SPEC consumption`):** **SOFT BLOCK.** Ask the user to split `SPEC.md`, switch accounts, or explicitly confirm `-ForceQuota`.
   - **Exit `12` (`UNKNOWN`):** No local `~/.codex/sessions/` telemetry found. Ask the user to check `/status` in `codex` (or `https://chatgpt.com/codex/settings/usage`) and provide `-ManualRemainingPct <pct>` (or confirm `-ForceQuota`).
   - **Exit `0` (`PASS`):** Proceed to Phase 3.

### Phase 3: Isolated Codex Worker Execution (WSL2)
Run `.agent/scripts/run-codex-worker.ps1` (single command outside sandbox so `wsl.exe` and OpenAI API can connect):

- **First attempt (new task):**
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\.agent\scripts\run-codex-worker.ps1 -ResetAttempt -TimeoutSeconds 300 -MaxRetries 1
  ```
- **Retry attempt (capped at `MaxRetries <= 2`):**
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\.agent\scripts\run-codex-worker.ps1 -TimeoutSeconds 300 -MaxRetries 1
  ```

**Log Discipline (Never read full `execution.log`):**
- On `exit 0`: read only `.agent/handoff/last-message.md`.
- On non-zero exit: read only the last 60 lines (`Get-Content .agent/handoff/execution.log -Tail 60`).
- On `exit 124` (Hard Timeout) or `exit 1`/`10`/`11`/`12`/`13`: **Instant Trip Circuit Breaker** — stop immediately and escalate to the user.

### Phase 4: Independent Audit & Circuit Breakers (Gemini)
1. **Write Boundary Audit** (runs sandboxed):
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\.agent\scripts\audit-boundaries.ps1
   ```
   - **Exit `2` (`VIOLATION`):** **Instant Trip Circuit Breaker!** Do not retry or accept. Report out-of-bounds / forbidden files to the user with rollback commands.
2. **Independent `git diff` & Architectural Review (Reviewer Role):** Run `git diff --stat` and `git diff`, **read every newly created file in full**, and verify full conformance to `## 3. Technical Contract` **plus** the **Section 6 Architectural & Maintainability Rubric** in `.agent/rules/cross-model-orchestration.md` (clear separation of concerns, Next-Feature extensibility, system cohesion, authentic tests, and zero "pass-test-only" hacks).
3. **Independent Verification Gate:** Run the `ruff check` and `pytest` commands (plus any broader regression tests) directly as Gemini. Never rely on Codex's self-reported pass status.
4. **Decide Outcome:**
   - **PASS (Checks + Architectural Review PASS):** Report summary, architectural review verdict, diff overview, and verification results to the user.
   - **FAIL (Contract/Tests/Architecture) with retry budget left (`attempt < MaxRetries + 1`):** Append concise `## 5. Retry Delta (Attempt N)` to `.agent/handoff/SPEC.md` (including structural/refactor directives, no raw logs), then re-run Phase 2 & Phase 3.
   - **FAIL with budget exhausted or Instant Trip:** Stop delegating and deliver an **Escalation Report** (status, attempt count, `git status --short`, condensed error/review excerpt, and next-step options).
