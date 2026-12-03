---
name: update-results
description: Regenerate MoneyballML's results and update README.md tables from the actual output files, never by hand. Use after a model, feature or data change, or when README numbers might be stale.
---

# Update README results from real output

1. Confirm `data/` has `Batting.csv`, `People.csv`, `Salaries.csv`, `Fielding.csv`. If not, stop and say so:
   numbers cannot be regenerated without the Lahman data.
2. Re-run only the modules affected by the change (see the commands in CLAUDE.md). Each writes to `results/`.
3. For every README number you change, note the file and key it came from (e.g.
   `results/metrics.json → rolling.pooled.ridge`). Copy values with the README's existing rounding.
4. Keep the "How the reported numbers fit together" table consistent with any headline that moved.
5. Hand the edited README to the `results-auditor` subagent and fix every mismatch it reports.
6. Summarise for the user: old value → new value for each changed number, and which claims in
   "Key findings" changed meaning (e.g. an interval now contains zero).
