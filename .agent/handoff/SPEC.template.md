# Task Specification — <TASK_ID>: <Short Imperative Title>

- **Owner (Orchestrator):** Gemini (Antigravity)
- **Worker:** OpenAI Codex CLI (WSL2, `--sandbox workspace-write`)
- **Created:** YYYY-MM-DD HH:MM
- **Retry Budget:** Max 1 retry (2 total attempts)

---

## 1. Context Pointers

Read these files to understand existing architecture, conventions, and interfaces. Do **not** modify them unless explicitly listed in `Write Boundaries -> Allowed to Modify / Create`.

- `<path/to/context_file_1.py>` — Brief note on relevant classes/functions (`ClassName`, `func_name`).
- `<path/to/context_file_2.py>` — Brief note on schemas or contracts to preserve.

---

## 2. Write Boundaries

### Allowed to Modify / Create
<!-- List one relative path (or narrow glob) per bullet. At least one entry is required. -->
- `<path/to/target_module.py>`
- `<test/test_target_module.py>`

### Strictly Read-Only / Forbidden
<!-- Protected paths in addition to built-in defaults (.agent/**, .agents/**, .git/**, .env, .gitignore, requirements.txt, docker-compose.yaml). -->
- `.agent/**`
- `.agents/**`
- `.git/**`
- `.env`
- `.gitignore`
- `requirements.txt`
- `docker-compose.yaml`
- `<path/to/sensitive_module_do_not_touch.py>`

---

## 3. Technical Contract

### Objective
Describe the exact behavioral change or feature to implement.

### Inputs & Outputs
- **Inputs:** Types, constraints, default values, schema references.
- **Outputs:** Return types, side effects, response payloads.

### Invariants & Edge Cases
- Edge case 1 -> Expected behavior / exact exception type.
- Edge case 2 -> Expected behavior / backwards-compatibility rule.

### Architecture & Extensibility Standards
- **Module Boundaries & Separation of Concerns:** Specify how responsibilities should be split across files/classes/functions (e.g., schemas vs. domain rules vs. adapters/orchestration).
- **Extension Points:** Specify registries, mappings, protocols/ABCs, or shared helpers so future features can be added without modifying core control flow or duplicating logic.
- **Prohibited Shortcuts:** No hardcoded test-specific branches, no duplicated handlers, no `if/elif` sprawl where a mapping/strategy fits, and no swallowed exceptions.

### Acceptance Criteria
- [ ] Criterion 1 (observable & testable)
- [ ] Criterion 2 (observable & testable)
- [ ] Clean modular organization & future extensibility (passes Section 6 Architectural Review)
- [ ] Zero edits outside `Allowed to Modify / Create`
- [ ] All commands in `Verification Gate` exit with code `0`

---

## 4. Verification Gate

Run all commands below locally inside WSL2 before finishing and confirm exit code `0`.
*(Adjust interpreter prefix if using WSL2 venv vs Windows interop `./venv/Scripts/python.exe`.)*

```bash
ruff check <path/to/target_module.py> <test/test_target_module.py>
pytest <test/test_target_module.py> -q
```

<!--
## 5. Retry Delta (Attempt 2)
(Only added by Gemini on a retry round — concise root cause + required fix, no raw logs.)
-->
