"""Checks and experiments that make the reported results easier to verify and interpret.

python -m moneyballml.analysis --data data --results results     (a few minutes; run after
moneyballml.run, moneyballml.backtest and moneyballml.strategies --rolling)

Nothing is retrained: everything reuses saved predictions and models. Writes results/analysis.json.

1. Oracle share: how close each picking method came to the hindsight-optimal ("oracle") roster,
   which maximises the runs players ACTUALLY produced under the same budget. The oracle sees the
   future and is not a usable strategy; it is the ceiling.
2. Prospective salaries: the main roster experiments price players at their target-season salary,
   which is not known when a roster is built. Here players are priced with information available
   beforehand: their previous-season salary (league minimum if none), and the salary forecast from
   salary.py. Each roster's real payroll is then checked against the cap.
3. Sensitivity: how much the chosen roster changes when the cap, the projections or the ranges change.
4. Ridge coefficients: the largest standardised coefficients of the fitted primary model.
5. Coverage confidence intervals: Wilson 95% intervals for the 80% ranges' coverage, overall and
   by player group.
"""
import argparse
import json
from math import sqrt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .optimize import best_roster

BUDGETS = [b * 1_000_000 for b in np.arange(5, 100.1, 5.0)]
PICKERS = {"pred": "Ridge", "boosted_pred": "Boosting", "marcel_RC": "Marcel", "traditional_pred": "Traditional stats"}


def _roster_actual(season, budget, value, cost="target_salary"):
    try:
        r = best_roster(season, budget, value=value, cost=cost)
    except ValueError:
        return None
    return r


# ---------- 1. oracle share ----------
def oracle_share(rolling, budgets=BUDGETS):
    """Per season and pooled: each picker's actual Runs Created as a share of the oracle's.

    Share = sum over budgets of the picker roster's actual RC / sum over budgets of the oracle's.
    """
    out, totals = {}, {k: 0.0 for k in list(PICKERS) + ["oracle"]}
    for y, season in rolling.groupby("target_year"):
        sums = {k: 0.0 for k in totals}
        for b in budgets:
            o = _roster_actual(season, b, "target_RC")
            if o is None:
                continue
            sums["oracle"] += o.target_RC.sum()
            for col in PICKERS:
                r = _roster_actual(season, b, col)
                sums[col] += r.target_RC.sum()
        out[str(int(y))] = {PICKERS.get(k, "Oracle (hindsight)"): (100 * v / sums["oracle"] if k != "oracle" else v)
                            for k, v in sums.items()}
        for k in totals:
            totals[k] += sums[k]
    out["all"] = {PICKERS.get(k, "Oracle (hindsight)"): (100 * v / totals["oracle"] if k != "oracle" else v) for k, v in totals.items()}
    return out


# ---------- 2. prospective salaries ----------
def add_prior_salary(rolling, salaries):
    """Price each player at his salary in season t (the season before the target), league minimum if none."""
    sal = salaries.groupby(["playerID", "yearID"]).salary.sum()
    minimum = salaries.groupby("yearID").salary.min()
    df = rolling.copy()
    t = df.target_year - 1
    df["prior_salary"] = [sal.get((p, int(y)), np.nan) for p, y in zip(df.playerID, t)]
    df["prior_known"] = df.prior_salary.notna()
    df["prior_salary"] = df.prior_salary.fillna(t.map(minimum))
    return df


def prospective_rosters(rolling, budgets=BUDGETS, cost="prior_salary"):
    """Compare picking with target-season salaries (retrospective) against a prospective cost column:
    previous-season salaries ("prior_salary") or forecast salaries ("salary_forecast").

    Both are scored on actual Runs Created. For prospective rosters we also report the real
    target-season payroll, which can exceed the cap when the cost estimate is wrong.
    """
    rows = []
    for y, season in rolling.groupby("target_year"):
        season = season[season.target_salary.notna()]
        for b in budgets:
            for col, name in list(PICKERS.items()) + [("target_RC", "Oracle (hindsight)")]:
                retro = _roster_actual(season, b, col)
                pro = _roster_actual(season, b, col, cost=cost)
                if retro is None or pro is None:
                    continue
                rows.append(dict(season=int(y), budget=b, picker=name,
                                 retro_actual=retro.target_RC.sum(), pro_actual=pro.target_RC.sum(),
                                 pro_real_payroll=pro.target_salary.sum(), pro_over_cap=bool(pro.target_salary.sum() > b),
                                 pro_over_cap_10=bool(pro.target_salary.sum() > 1.1 * b), payroll_ratio=pro.target_salary.sum() / b,
                                 overlap=len(set(retro.playerID) & set(pro.playerID))))
    df = pd.DataFrame(rows)
    summary = df.groupby("picker").agg(retro_actual=("retro_actual", "mean"), pro_actual=("pro_actual", "mean"),
                                       pro_over_cap_pct=("pro_over_cap", lambda s: 100 * s.mean()),
                                       pro_over_cap_10_pct=("pro_over_cap_10", lambda s: 100 * s.mean()),
                                       median_payroll_ratio=("payroll_ratio", "median"),
                                       mean_overlap=("overlap", "mean"), cases=("overlap", "size"))
    summary["pro_minus_retro"] = summary.pro_actual - summary.retro_actual
    payroll_ratio = (df.pro_real_payroll / df.budget)
    return dict(cost=cost, summary=summary.round(2).reset_index().to_dict("records"),
                real_payroll_vs_cap=dict(median=float(payroll_ratio.median()), p90=float(payroll_ratio.quantile(0.9)),
                                         over_cap_pct=float(100 * (payroll_ratio > 1).mean()),
                                         over_cap_10_pct=float(100 * (payroll_ratio > 1.1).mean())),
                cases=int(len(df) / (len(PICKERS) + 1)))


# ---------- 3. sensitivity ----------
def sensitivity(season, budgets=(10e6, 20e6, 40e6, 60e6, 80e6), draws=200, seed=0):
    """How the expected-runs roster changes when assumptions change. Overlap = players kept, out of 8."""
    rng = np.random.default_rng(seed)
    season = season[season.target_salary.notna()].copy()
    rows = []
    for b in budgets:
        base = best_roster(season, b)
        ids = set(base.playerID)
        base_actual = base.target_RC.sum()

        def record(name, r, extra=None):
            rows.append(dict(budget=b, scenario=name, overlap=len(ids & set(r.playerID)),
                             actual_change=float(r.target_RC.sum() - base_actual), **(extra or {})))

        record("cap 10% lower", best_roster(season, 0.9 * b))
        record("cap 10% higher", best_roster(season, 1.1 * b))
        ov, ac = [], []
        for _ in range(draws):
            s = season.assign(noisy=season.pred * (1 + rng.normal(0, 0.05, len(season))))
            r = best_roster(s, b, value="noisy")
            ov.append(len(ids & set(r.playerID))); ac.append(r.target_RC.sum() - base_actual)
        rows.append(dict(budget=b, scenario="projections +/-5% noise", overlap=float(np.mean(ov)),
                         actual_change=float(np.mean(ac)), overlap_min=int(min(ov))))
        floor = best_roster(season, b, value="pred_lo")
        wide = season.assign(lo_wide=season.pred - 1.5 * (season.pred - season.pred_lo))
        floor_wide = best_roster(wide, b, value="lo_wide")
        rows.append(dict(budget=b, scenario="floor strategy: ranges 50% wider", overlap=len(set(floor.playerID) & set(floor_wide.playerID)),
                         actual_change=float(floor_wide.target_RC.sum() - floor.target_RC.sum())))
    df = pd.DataFrame(rows)
    return dict(by_budget=df.round(2).to_dict("records"),
                summary=df.groupby("scenario").agg(mean_overlap=("overlap", "mean"), mean_actual_change=("actual_change", "mean"))
                .round(2).reset_index().to_dict("records"),
                note="Replacement level does not affect roster selection: every strategy fills fixed position slots, so "
                     "subtracting a per-position constant from every player at that position leaves the choice unchanged. "
                     "It only changes value-above-replacement rankings.")


# ---------- 4. Ridge coefficients ----------
def ridge_coefficients(model_path, top=12):
    b = joblib.load(model_path)
    pipe, cols = b["ridge"], b["ridge_features"]
    coef = pd.Series(pipe[-1].coef_, index=cols)
    order = coef.abs().sort_values(ascending=False).index[:top]
    corr_note = ("Coefficients are per standard deviation of each feature. Correlated features (this season's, last "
                 "season's and 3-season Runs Created, runs, RBI) share and sometimes offset credit, so a single "
                 "coefficient is not that statistic's effect on its own.")
    return dict(alpha=float(pipe[-1].alpha), intercept=float(pipe[-1].intercept_), n_features=len(cols),
                top=[dict(feature=f, coef=float(coef[f])) for f in order], note=corr_note)


# ---------- 5. coverage confidence intervals ----------
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def coverage_with_ci(rolling):
    inside = (rolling.target_RC >= rolling.pred_lo) & (rolling.target_RC <= rolling.pred_hi)
    groups = {
        "All players": pd.Series("all", index=rolling.index),
        "Age (season t)": pd.cut(rolling.age, [0, 25, 29, 33, 60], labels=["25 and under", "26-29", "30-33", "34 and over"]),
        "Plate appearances (season t)": pd.cut(rolling.PA, [0, 299, 499, 2000], labels=["100-299 (part-time)", "300-499", "500+ (regular)"]),
        "Seasons of history": pd.cut(rolling.seasons_seen, [0, 1, 2, 99], labels=["1 (newcomer)", "2", "3 or more (established)"]),
        "Test season": rolling.target_year.astype(str),
    }
    out = []
    for gname, key in groups.items():
        for val, idx in rolling.groupby(key, observed=True).groups.items():
            k, n = int(inside[idx].sum()), len(idx)
            lo, hi = wilson(k, n)
            out.append(dict(group=gname, value=str(val), n=n, coverage_pct=100 * k / n, ci_low=lo, ci_high=hi,
                            below_pct=100 * float((rolling.target_RC[idx] < rolling.pred_lo[idx]).mean()),
                            above_pct=100 * float((rolling.target_RC[idx] > rolling.pred_hi[idx]).mean()),
                            target_inside_ci=bool(lo <= 80 <= hi)))
    return out


def salary_forecasts(data_dir, years):
    """Out-of-time salary forecasts for every scored hitter (see salary.py)."""
    from .data import load
    from .features import build_panel, hitters
    from .salary import evaluate, forecast, load_inputs, salary_frame
    people, salaries = load_inputs(data_dir)
    fc = forecast(salary_frame(hitters(build_panel(load(data_dir))), people, salaries), years)
    return fc, evaluate(fc)


def load_rolling(data_dir, results_dir):
    rolling = pd.read_csv(Path(results_dir) / "backtest_predictions.csv")
    sal = pd.read_csv(Path(data_dir) / "Salaries.csv")
    s = sal.groupby(["playerID", "yearID"], as_index=False).salary.sum().rename(columns={"yearID": "target_year", "salary": "target_salary"})
    rolling = rolling.merge(s, on=["playerID", "target_year"], how="left")
    return add_prior_salary(rolling, sal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    res = Path(a.results)
    rolling = load_rolling(a.data, res)
    priced = rolling[rolling.target_salary.notna()]
    print("Oracle share", flush=True)
    orc = oracle_share(priced)
    print("Salary forecasts", flush=True)
    fc, salary_eval = salary_forecasts(a.data, sorted(rolling.target_year.unique()))
    rolling = rolling.merge(fc[["playerID", "target_year", "salary_forecast"]], on=["playerID", "target_year"], how="left")
    print("Prospective salaries", flush=True)
    pro = prospective_rosters(rolling)
    forecast_pricing = prospective_rosters(rolling, cost="salary_forecast")
    print("Sensitivity", flush=True)
    holdout = pd.read_csv(res / "predictions.csv")
    sens = sensitivity(holdout[holdout.target_year == holdout.target_year.max()])
    out = dict(oracle_share=orc, prospective=pro, forecast_pricing=forecast_pricing, salary_model=salary_eval, sensitivity=sens,
               ridge=ridge_coefficients(res / "model.joblib"), coverage=coverage_with_ci(rolling),
               prior_salary_known_pct=float(100 * rolling.prior_known.mean()))
    (res / "analysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"salary_model_pooled": salary_eval["pooled"], "previous_salary_pricing": pro["real_payroll_vs_cap"],
                      "forecast_pricing": forecast_pricing["real_payroll_vs_cap"], "forecast_rosters": forecast_pricing["summary"]}, indent=1))


if __name__ == "__main__":
    main()
