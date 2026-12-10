---
trigger: always_on
---

# Anti-AI-Slop & Engineering Hygiene Rules

Apply these standards to every edit, code review, and `/delegate-codex` specification or diff audit in this repository:

1. **No Copy-Paste Patching**
   - When extending parsers, configuration loaders, dispatch tables, or validators, merge new fields into the existing data structure or loop rather than duplicating an almost-identical block below it.
   - Extract a shared helper or parameterize differences instead of repeating multi-line conditional/error-handling blocks.

2. **ASCII Punctuation in Code & Contracts**
   - Use standard ASCII apostrophes (`'`), straight quotes (`"`), and hyphens (`-`) in code, user-facing refusal/error strings, schemas, and tests. Never introduce typographic curly quotes (`’`, `“`, `”`) or invisible/non-breaking whitespace in source literals.

3. **Deduplicate Repeated Expensive Calls**
   - When an orchestration node or service validates/processes multiple fields that frequently hold identical strings (such as `response.message` and `child_results[*].message`), cache results per unique input within that invocation so LLM, DB, or external API calls are not duplicated.

4. **Domain-Safe Heuristics & Mutation-Metadata Consistency**
   - Any regex or heuristic scanner (PII, injection, content safety) must explicitly guard against domain false positives (`UUID`s, `ORD-*`/`RET-*` IDs, tracking/transaction numbers, `VND` currency amounts, and normal return/refund prose) and ship with regression tests for those edge cases.
   - Returned findings/audit metadata must reflect the exact edits/redactions actually applied (1-to-1 consistency after overlap resolution), never unapplied candidates.

5. **No Speculative Abstractions or Dead Code**
   - Keep implementations minimal and directly tied to current requirements. Do not add unused classes, speculative plugin hooks, pass-through wrappers, or comments that narrate obvious syntax instead of non-obvious *why*.

6. **Pre-Commit Hygiene & Secret Safety**
   - Never place real API keys, tokens, or credentials in `.env.example`, tests, or docs—use empty values or clear dummy placeholders.
   - Run `ruff check` and targeted `pytest` (`python -B` when avoiding stray bytecode) after the final edit, and clean any generated `__pycache__/*.pyc` files before finishing.
