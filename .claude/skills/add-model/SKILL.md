---
name: add-model
description: Add a new prediction model to MoneyballML and evaluate it the same way as the existing seven (rolling 2011-2016 backtest + paired player-level bootstrap against Ridge). Use when asked to try, add or compare a model.
---

# Add and evaluate a new model

The question is never "is it good?" but "does it reliably beat Ridge out of time?". Follow these steps in order.

1. **Read first:** `moneyballml/model.py` (how models are built and tuned) and `moneyballml/compare.py`
   (how the comparison table and bootstrap intervals are produced). Match their patterns.
2. **Implement** the model next to the existing ones. Rules:
   - Use only the 55 features from `features.py` (or a documented subset).
   - Any tuning uses season-ordered folds **inside the training seasons**. No test-season data.
   - Set `random_state` so results reproduce.
3. **Test on fake data:** add a test in `tests/test_pipeline.py` that fits the model on
   `write_fake_lahman` data and checks predictions are finite and the right length. Run `/run-checks`.
4. **Leakage review:** delegate to the `leakage-reviewer` subagent with the diff. Fix anything it flags
   before running on real data.
5. **Evaluate** (needs the Lahman CSVs in `data/`): `python -m moneyballml.compare`.
   Report pooled RMSE and the 95% bootstrap interval for RMSE(new) - RMSE(Ridge).
   - Interval entirely above 0 → worse than Ridge. Entirely below 0 → better. Contains 0 → indistinguishable.
6. **README:** only if the user wants it recorded, add one row to the "Model comparison" table using
   `/update-results`. Do not change which model is primary.
