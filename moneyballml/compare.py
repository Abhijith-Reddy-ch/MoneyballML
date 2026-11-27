"""Model comparison on the rolling-origin seasons (run moneyballml.backtest first).

python -m moneyballml.compare --data data --out results

Adds Elastic Net and Random Forest to the Ridge, boosted and linear models from the backtest,
plus two fixed equal-weight ensembles (no weights are fitted, so nothing is tuned on test data).
Every model is scored on exactly the same player-seasons. Regularisation strength and forest
leaf size are chosen per test season with season-ordered folds inside the training seasons.
The recommended model is the simplest one whose error is statistically indistinguishable from
the best (paired bootstrap over players).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .backtest import TEST_YEARS, bootstrap_diff
from .data import load
from .features import build_panel, feature_columns, hitters
from .model import career_weights, rmse, season_folds

CANDIDATES = {
    "elastic_net": (lambda a: make_pipeline(StandardScaler(), ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000)),
                    [0.01, 0.05, 0.2, 0.5]),
    "random_forest": (lambda leaf: RandomForestRegressor(n_estimators=300, min_samples_leaf=leaf, max_features=0.33,
                                                         n_jobs=-1, random_state=42), [5, 20]),
}
LABELS = {
    "linear_all_pred": "Linear regression",
    "pred": "Ridge",
    "elastic_net": "Elastic Net",
    "random_forest": "Random Forest",
    "boosted_pred": "Gradient boosting + RFE",
    "ens_lin_boost": "Ensemble: linear + boosting",
    "ens_all": "Ensemble: linear + forest + boosting",
    "marcel_RC": "Marcel (baseline)",
}
# Simplest first: used to pick the simplest model that is as good as the best.
COMPLEXITY = ["linear_all_pred", "pred", "elastic_net", "random_forest", "boosted_pred", "ens_lin_boost", "ens_all"]


def _fit(name, param, X, y, w):
    make = CANDIDATES[name][0]
    m = make(param)
    if name == "random_forest":
        return m.fit(X, y, sample_weight=w)
    return m.fit(X, y)


def tuned_predict(name, train, test, cols):
    grid = CANDIDATES[name][1]
    scores = []
    for p in grid:
        errs = []
        for tr, va in season_folds(train):
            m = _fit(name, p, tr[cols], tr.target_RC, career_weights(tr))
            errs.append(rmse(va.target_RC, m.predict(va[cols])))
        scores.append(np.mean(errs))
    best = grid[int(np.argmin(scores))]
    m = _fit(name, best, train[cols], train.target_RC, career_weights(train))
    return m.predict(test[cols]), best


def compare(panel, backtest_preds, years=TEST_YEARS):
    cols = feature_columns()
    frames, chosen = [], {}
    for y in years:
        train, test = panel[panel.target_year < y], panel[panel.target_year == y].copy()
        for name in CANDIDATES:
            test[name], chosen.setdefault(name, {})[int(y)] = tuned_predict(name, train, test, cols)
        frames.append(test[["playerID", "target_year", *CANDIDATES]])
        print(f"  {y} done", flush=True)
    df = backtest_preds.merge(pd.concat(frames), on=["playerID", "target_year"], how="inner", validate="one_to_one")
    if len(df) != len(backtest_preds):
        raise RuntimeError("Model comparison rows do not match the backtest rows")
    df["ens_lin_boost"] = (df.linear_all_pred + df.boosted_pred) / 2
    df["ens_all"] = (df.linear_all_pred + df.random_forest + df.boosted_pred) / 3

    models = [c for c in LABELS]
    pooled = {c: rmse(df.target_RC, df[c]) for c in models}
    per_season = {int(y): {c: rmse(g.target_RC, g[c]) for c in models} for y, g in df.groupby("target_year")}
    best = min(COMPLEXITY, key=pooled.get)
    vs_best = {c: bootstrap_diff(df, c, model=best) for c in COMPLEXITY if c != best}
    # Simplest model whose 95% interval against the best includes zero.
    pick = next(c for c in COMPLEXITY if c == best or vs_best[c]["ci_low"] <= 0)
    return dict(labels=LABELS, complexity=COMPLEXITY, rows=len(df), pooled_rmse=pooled, per_season=per_season,
                best=best, versus_best=vs_best, recommended=pick, chosen_params=chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--mlflow", action="store_true", help="record this run with MLflow (see tracking.py)")
    a = ap.parse_args()
    preds = pd.read_csv(Path(a.out) / "backtest_predictions.csv")
    panel = hitters(build_panel(load(a.data)))
    print("Model comparison", flush=True)
    out = compare(panel, preds)
    (Path(a.out) / "models.json").write_text(json.dumps(out, indent=2))
    if a.mlflow:
        from .tracking import log_run
        log_run("compare", params=dict(candidates={k: v[1] for k, v in CANDIDATES.items()}, best=out["best"], recommended=out["recommended"]),
                metrics=dict(pooled_rmse={LABELS[k]: v for k, v in out["pooled_rmse"].items()}),
                artifacts=[Path(a.out) / "models.json"])
    for c in COMPLEXITY + ["marcel_RC"]:
        print(f"  {LABELS[c]:40s} {out['pooled_rmse'][c]:.2f}")
    print("best:", LABELS[out["best"]], " recommended:", LABELS[out["recommended"]])


if __name__ == "__main__":
    main()
