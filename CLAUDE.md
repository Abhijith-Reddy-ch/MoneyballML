# MoneyballML: notes for Claude Code

Uncertainty-aware MLB hitter valuation and salary-capped roster optimisation (Lahman data, 2007-2016).
See README.md for the method and every reported number.

## Rules that protect the results
- **No look-ahead.** A feature for season t may use only season t and earlier. Tuning uses season-ordered
  folds inside the training seasons. Never fit, tune or calibrate anything on a test season.
- **README numbers come from code output only.** Never type a number into README.md by hand or from memory.
  Re-run the module that produces it (`backtest`, `compare`, `strategies`, `analysis`, `salary`) and copy
  from its output in `results/`. Use the `/update-results` skill.
- **Pinned versions.** `requirements.txt` holds the exact versions behind the README. Do not upgrade a
  package without re-running the pipeline and updating the numbers (a pandas upgrade once moved the headline).
- **Lahman CSVs are not committed** (`data/*.csv`, licence is separate). Tests use `moneyballml/fakedata.py`.
- **Ridge is the primary model** everywhere (predictions, SHAP, rosters, API, dashboard). Changing that is a
  research decision, not a refactor: ask first.

## Commands
    python -m pytest -q                          # tests on fake data (~30 s)
    python -m moneyballml.run --data data        # full pipeline -> results/
    python -m moneyballml.backtest               # rolling 2011-2016 backtest
    python -m moneyballml.export                 # app/data.js for the dashboard
    python -m http.server 8765 --directory app   # dashboard

## Claude Code setup in this repo (.claude/)
- Skills: `/run-checks`, `/add-model`, `/update-results`
- Subagents: `leakage-reviewer` (read-only look-ahead audit), `results-auditor` (README vs results/)
- Hooks: auto-format edited Python with ruff; block edits to data CSVs and silent version changes;
  run the test suite before Claude finishes a turn that changed Python code.
