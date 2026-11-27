"""Scientific checks on the model, beyond the single 2015-16 holdout.

python -m moneyballml.backtest --data data --out results     (about 20 minutes)

1. Rolling-origin backtest: for each test season Y in 2011-2016, train and tune only on
   target seasons before Y, then score Y. Same protocol as moneyballml.run, one season at a time.
2. Paired bootstrap: is the primary (Ridge) model's edge over each other model robust? Players are
   resampled (not rows), because one player can appear in several test seasons.
3. Feature ablation E1-E5 with the same rolling origins.
4. 80% range coverage by season and by player group.
5. Cold start and selection bias: who the model covers, and how it does with little history.
Writes results/backtest.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .data import load
from .features import RATES, TRADITIONAL, build_panel, feature_columns, hitters
from .model import booster, career_weights, evaluate, rmse

TEST_YEARS = list(range(2011, 2017))
# Smaller grid than the main run (4 settings instead of 12) to keep six tuning runs affordable.
ROLLING_GRID = [dict(k=k, n_estimators=300, max_depth=d) for k in (20, 30) for d in (2, 3)]

MODELS = {  # column in the prediction frame -> display name
    "pred": "Ridge",
    "boosted_pred": "boosted + RFE",
    "linear_all_pred": "linear, all features",
    "marcel_RC": "Marcel",
    "traditional_pred": "linear, traditional stats",
    "RC": "repeat last season",
}


# ---------- 1. rolling origin ----------
def rolling_origin(panel, years=TEST_YEARS, grid=ROLLING_GRID):
    seasons, frames = [], []
    for y in years:
        report, test = evaluate(panel[panel.target_year <= y], test_seasons=1, grid=grid)
        iv = report["interval"]
        seasons.append(dict(season=int(y), train_rows=report["train_rows"], test_rows=report["test_rows"],
                            best_params=report["best_params"],
                            rmse={MODELS[c]: rmse(test.target_RC, test[c]) for c in MODELS},
                            coverage_pct=iv["coverage_pct"], below_pct=iv["below_pct"],
                            above_pct=iv["above_pct"], mean_width=iv["mean_width"]))
        frames.append(test)
        print(f"  {y}: Ridge {seasons[-1]['rmse']['Ridge']:.2f}  boosted {seasons[-1]['rmse']['boosted + RFE']:.2f}  Marcel {seasons[-1]['rmse']['Marcel']:.2f}"
              f"  coverage {iv['coverage_pct']:.1f}%", flush=True)
    return seasons, pd.concat(frames, ignore_index=True)


# ---------- 2. paired bootstrap ----------
def bootstrap_diff(df, base, model="pred", n_boot=2000, seed=0):
    """RMSE(base) - RMSE(model), resampling players. Positive means the model is better."""
    se = df.assign(m=(df[model] - df.target_RC) ** 2, b=(df[base] - df.target_RC) ** 2)
    g = se.groupby("playerID").agg(m=("m", "sum"), b=("b", "sum"), n=("m", "size"))
    S_m, S_b, N = (g[c].to_numpy(float) for c in ("m", "b", "n"))
    rng = np.random.default_rng(seed)
    P = len(g)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, P, P), minlength=P)
        n = w @ N
        diffs[i] = np.sqrt(w @ S_b / n) - np.sqrt(w @ S_m / n)
    point = rmse(df.target_RC, df[base]) - rmse(df.target_RC, df[model])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(diff=float(point), pct=float(100 * point / rmse(df.target_RC, df[base])),
                ci_low=float(lo), ci_high=float(hi), share_model_better=float((diffs > 0).mean()),
                players=P, rows=len(df))


# ---------- 3. ablation ----------
def ablation_sets():
    hist = [f"{c}_{s}" for c in RATES + ["PA"] for s in ("lag1", "avg3")]
    return {
        "E1": ("Traditional statistics", list(TRADITIONAL)),
        "E2": ("Efficiency statistics", RATES + ["PA"]),
        "E3": ("Efficiency + age", RATES + ["PA", "age"]),
        "E4": ("Efficiency + age + history", RATES + ["PA", "age"] + hist),
        "E5": ("All engineered features", feature_columns()),
    }


def ablation(panel, years=TEST_YEARS, n_estimators=300, max_depth=3):
    """Linear and boosted models on each feature set. No RFE or tuning, so only the features change."""
    rows = []
    for key, (label, cols) in ablation_sets().items():
        err = {"linear": [], "boosted": []}
        per_season = {"linear": {}, "boosted": {}}
        for y in years:
            train, test = panel[panel.target_year < y], panel[panel.target_year == y]
            lin = LinearRegression().fit(train[cols], train.target_RC).predict(test[cols])
            b = booster(n_estimators, max_depth)
            b.fit(train[cols], train.target_RC, sample_weight=career_weights(train))
            for name, p in (("linear", lin), ("boosted", b.predict(test[cols]))):
                err[name].append((p - test.target_RC.to_numpy()) ** 2)
                per_season[name][int(y)] = rmse(test.target_RC, p)
        rows.append(dict(id=key, label=label, n_features=len(cols),
                         linear=float(np.sqrt(np.concatenate(err["linear"]).mean())),
                         boosted=float(np.sqrt(np.concatenate(err["boosted"]).mean())),
                         per_season=per_season))
        print(f"  {key} {label}: linear {rows[-1]['linear']:.2f}  boosted {rows[-1]['boosted']:.2f}", flush=True)
    return rows


# ---------- 4. interval coverage by group ----------
def _coverage(df):
    inside = (df.target_RC >= df.pred_lo) & (df.target_RC <= df.pred_hi)
    return dict(rows=len(df), coverage_pct=100 * float(inside.mean()),
                below_pct=100 * float((df.target_RC < df.pred_lo).mean()),
                above_pct=100 * float((df.target_RC > df.pred_hi).mean()),
                mean_width=float((df.pred_hi - df.pred_lo).mean()))


def coverage_groups(pooled):
    groups = {
        "age": pd.cut(pooled.age, [0, 25, 29, 33, 60], labels=["25 and under", "26-29", "30-33", "34 and over"]),
        "plate appearances (season t)": pd.cut(pooled.PA, [0, 299, 499, 2000], labels=["100-299", "300-499", "500+"]),
        "prior Runs Created": pd.qcut(pooled.RC, 3, labels=["bottom third", "middle third", "top third"]),
        "seasons of history": pd.cut(pooled.seasons_seen, [0, 1, 2, 99], labels=["1", "2", "3 or more"]),
    }
    out = {"overall": _coverage(pooled)}
    for name, key in groups.items():
        out[name] = {str(k): _coverage(g) for k, g in pooled.groupby(key, observed=True)}
    return out


# ---------- 5. cold start and selection bias ----------
def cold_start(pooled):
    hist = pd.cut(pooled.seasons_seen, [0, 1, 2, 99], labels=["1", "2", "3 or more"])
    out = {}
    for k, g in pooled.groupby(hist, observed=True):
        out[str(k)] = dict(rows=len(g), **{MODELS[c]: rmse(g.target_RC, g[c]) for c in MODELS})
    return out


def population(raw, min_pa=100):
    """Who is in the modelled population, and who drops out before scoring."""
    df = raw.copy()
    df["PA"] = df.AB + df.BB + df.HBP + df.SH + df.SF
    last = df.yearID.max()
    seasons = df[df.yearID < last]
    nxt = set(zip(df.playerID, df.yearID))
    returned = np.array([(p, y + 1) in nxt for p, y in zip(seasons.playerID, seasons.yearID)])
    position = seasons.POS.notna().to_numpy()
    enough = (seasons.PA >= min_pa).to_numpy()
    eligible = position & enough
    return dict(
        batter_seasons=int(len(seasons)),
        without_fielding_position=int((~position).sum()),
        position_player_seasons_under_min_pa=int((position & ~enough).sum()),
        eligible_seasons=int(eligible.sum()),
        eligible_not_back_next_season=int((eligible & ~returned).sum()),
        eligible_not_back_pct=100 * float((eligible & ~returned).mean() / eligible.mean()),
        min_pa=min_pa,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--mlflow", action="store_true", help="record this run with MLflow (see tracking.py)")
    a = ap.parse_args()

    raw = load(a.data)
    panel = hitters(build_panel(raw))
    print("Rolling-origin backtest", flush=True)
    seasons, pooled = rolling_origin(panel)
    pooled_rmse = {MODELS[c]: rmse(pooled.target_RC, pooled[c]) for c in MODELS}
    print("Bootstrap", flush=True)
    boot = {MODELS[c]: bootstrap_diff(pooled, c, n_boot=a.boot) for c in MODELS if c != "pred"}
    print("Ablation", flush=True)
    abl = ablation(panel)
    out = dict(
        protocol=dict(test_seasons=TEST_YEARS, grid=ROLLING_GRID, bootstrap_resamples=a.boot,
                      note="Each test season is scored by models trained and tuned only on earlier target seasons."),
        seasons=seasons, pooled_rmse=pooled_rmse, pooled_rows=len(pooled), bootstrap=boot,
        ablation=abl, coverage=coverage_groups(pooled), cold_start=cold_start(pooled),
        population=population(raw),
    )
    Path(a.out).mkdir(exist_ok=True)
    (Path(a.out) / "backtest.json").write_text(json.dumps(out, indent=2))
    if a.mlflow:
        from .tracking import log_run
        log_run("backtest", params=dict(test_seasons=TEST_YEARS, grid=ROLLING_GRID, bootstrap_resamples=a.boot),
                metrics=dict(pooled_rmse=pooled_rmse, coverage=out["coverage"]["overall"],
                             bootstrap={k: dict(diff=v["diff"], ci_low=v["ci_low"], ci_high=v["ci_high"]) for k, v in boot.items()},
                             ablation={r["id"]: dict(linear=r["linear"], boosted=r["boosted"]) for r in abl},
                             season_rmse={str(s["season"]): s["rmse"] for s in seasons}),
                artifacts=[Path(a.out) / "backtest.json"])
    pooled[["playerID", "POS", "target_year", "age", "PA", "seasons_seen", "RC", "pred", "boosted_pred", "pred_lo", "pred_hi",
            "linear_all_pred", "marcel_RC", "traditional_pred", "target_RC"]] \
        .to_csv(Path(a.out) / "backtest_predictions.csv", index=False)
    print(json.dumps({"pooled_rmse": pooled_rmse, "bootstrap": boot, "coverage": out["coverage"]["overall"],
                      "cold_start": out["cold_start"], "population": out["population"]}, indent=2))


if __name__ == "__main__":
    main()
