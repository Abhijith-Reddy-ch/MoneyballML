---
name: run-checks
description: Run MoneyballML's tests and lint, then fix what fails. Use before committing, after any change to moneyballml/ or tests/, or when asked to "check", "test" or "make CI green".
---

# Run checks and fix failures

1. Run the same test command CI runs:
   `python -m pytest -q`
2. Lint: `ruff check moneyballml tests` (skip with a note if ruff is not installed).
3. For each failure:
   - Read the failing test first and decide whether the **code** or the **test** is wrong. Tests encode
     research rules (no look-ahead, SHAP adds up, optimiser stays under the cap). Never weaken an assertion
     to make it pass; if a test looks wrong, stop and explain why instead of editing it.
   - Fix the smallest thing that explains the failure, then re-run only that test:
     `python -m pytest -q tests/test_pipeline.py::<test_name>`
4. A `ModuleNotFoundError` for a pinned package (e.g. shap) is an environment problem, not a code bug:
   report it and suggest `pip install -r requirements.txt`. Do not rewrite code to avoid the import.
5. Re-run the full suite once at the end and report: tests passed/failed, lint issues left, files changed.
