"""python -m moneyballml.run --data data --budget 40000000"""
import argparse
import json
from pathlib import Path

import numpy as np

from .aging import aging_curves
from .data import load
from .explain import explain, explain_linear
from .features import build_panel, hitters
from .model import evaluate, rmse
from .optimize import best_roster
from .serving import save_bundle
from .similar import FEATURES as SIM_FEATURES
from .similar import comp_forecast, similar_players
from .value import add_value, replacement_levels

PRED_COLS = ["playerID", "POS", "yearID", "target_year", "age", "PA", "RC", "OPS", "pred", "boosted_pred", "traditional_pred",
             "marcel_RC", "pred_lo", "pred_hi", "repl", "var", "var_floor", "var_per_m", "target_salary", "target_RC"]


def insights(raw, panel, test, models):
    """SHAP explanations, aging curves, similar players and replacement levels for the test seasons."""
    cols = models["ridge_features"]
    importance, rows, base = explain_linear(models["ridge"], test[cols])
    expl = {f"{p}|{y}": r for p, y, r in zip(test.playerID, test.target_year, rows)}
    boosted_importance, _, _ = explain(models["boosted"], test[models["boosted_features"]])

    sims = similar_players(panel, test)
    comp = np.array([comp_forecast(r, sims[(r.playerID, int(r.target_year))]) for r in test.itertuples()])
    ok = ~np.isnan(comp)
    return dict(
        shap=dict(model="Ridge", method="exact linear SHAP", base=base, importance=importance, players=expl,
                  features=cols, boosted_importance=boosted_importance),
        aging=aging_curves(raw),
        similar=dict(features=SIM_FEATURES, k=5,
                     players={f"{p}|{y}": v for (p, y), v in sims.items()},
                     comp_forecast_rmse=rmse(test.target_RC[ok], comp[ok]),
                     model_rmse_same_rows=rmse(test.target_RC[ok], test.pred[ok]), rows=int(ok.sum())),
        replacement={int(y): replacement_levels(g) for y, g in test.groupby("target_year")},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--first", type=int, default=2007)
    ap.add_argument("--last", type=int, default=2016)
    ap.add_argument("--budget", type=float, default=40_000_000)
    ap.add_argument("--mlflow", action="store_true", help="record this run with MLflow (see tracking.py)")
    a = ap.parse_args()

    raw = load(a.data, a.first, a.last)
    panel = hitters(build_panel(raw))
    report, test, models = evaluate(panel, return_model=True)
    test = add_value(test)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    test[PRED_COLS].to_csv(out / "predictions.csv", index=False)
    (out / "insights.json").write_text(json.dumps(insights(raw, panel, test, models)))
    save_bundle(out / "model.joblib", report, models)  # for the prediction service (api.py)

    season = test[test.target_year == max(report["test_seasons"])].copy()
    # Undervalued: ranked higher by the model than by traditional stats, per salary dollar.
    season["edge_per_million"] = (season.pred - season.traditional_pred) / (season.target_salary / 1e6)
    cols = ["playerID", "POS", "target_year", "pred", "traditional_pred", "target_salary", "target_RC"]
    season.dropna(subset=["target_salary"]).nlargest(25, "edge_per_million")[cols + ["edge_per_million"]] \
          .to_csv(out / "undervalued.csv", index=False)
    roster = best_roster(season, a.budget)
    roster[cols].to_csv(out / "roster.csv", index=False)
    print(json.dumps(report, indent=2))
    if a.mlflow:
        from .serving import library_versions
        from .tracking import log_run
        log_run("run", params=dict(model=report["primary"], ridge_alpha=report["ridge_alpha"], boosted=report["best_params"],
                                   test_seasons=report["test_seasons"], train_rows=report["train_rows"],
                                   seasons=f"{a.first}-{a.last}", libraries=library_versions()),
                metrics=dict(test_rmse=report["test_rmse"], rmse_reduction_pct=report["rmse_reduction_pct"],
                             interval=report["interval"], ridge_cv_rmse=report["ridge_cv_rmse"]),
                artifacts=[out / "metrics.json", out / "model.joblib"])
    print(roster[cols].to_string(index=False))


if __name__ == "__main__":
    main()
