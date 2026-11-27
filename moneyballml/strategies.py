"""Roster strategies and their backtest on the held-out seasons.

Each strategy is a different objective for the same integer program (salary cap, 1 C, 1B, 2B,
3B, SS and 3 OF). Every roster is scored on what its players actually produced that season.

Outcome scenarios for CVaR: each player's next-season Runs Created is drawn from a split normal
fitted to his calibrated 80% range (the 10th and 90th percentiles) around the point prediction,
floored at 0. Players are drawn independently, which ignores shared shocks (a league-wide
offence drop) and so understates team-level risk.
"""
import numpy as np
import pandas as pd

from .optimize import best_roster, cvar_roster

Z90 = 1.2815515655446004  # standard normal 90th percentile
N_SCENARIOS = 300
CVAR_ALPHA = 0.2

# name -> (kind, setting). "column" maximises a column; "cvar" maximises a CVaR objective.
STRATEGIES = {
    "expected": ("column", "pred"),
    "balanced": ("column", "v_balanced"),
    "cautious": ("column", "pred_lo"),
    "mean_cvar": ("cvar", 0.5),
    "cvar": ("cvar", 1.0),
    "marcel": ("column", "marcel_RC"),
    "traditional": ("column", "traditional_pred"),
}
# Six-season test only: also pick by the boosted model's predictions, to compare Ridge and boosting as pickers.
ROLLING_STRATEGIES = dict(STRATEGIES, boosted=("column", "boosted_pred"))
ROLLING_BUDGETS = [b * 1_000_000 for b in np.arange(5, 100.1, 5.0)]


def simulate(season, n=N_SCENARIOS, seed=0):
    rng = np.random.default_rng(seed)
    pred = season.pred.to_numpy(float)[:, None]
    sd_lo = ((season.pred - season.pred_lo) / Z90).clip(lower=0).to_numpy(float)[:, None]
    sd_hi = ((season.pred_hi - season.pred) / Z90).clip(lower=0).to_numpy(float)[:, None]
    z = rng.standard_normal((len(season), n))
    return np.maximum(0, pred + z * np.where(z > 0, sd_hi, sd_lo))


def _summary(r):
    return dict(ids=r.playerID.tolist(), cost=round(float(r.target_salary.sum()), 0),
                pred=round(float(r.pred.sum()), 1), lo=round(float(r.pred_lo.sum()), 1),
                actual=round(float(r.target_RC.sum()), 1), busts=int((r.target_RC < r.pred_lo).sum()))


def season_rosters(season, budgets, strategies=STRATEGIES, seed=0):
    """For one season: {budget: {strategy: summary}} for every feasible budget."""
    season = season.dropna(subset=["target_salary", "POS"]).reset_index(drop=True).copy()
    season["v_balanced"] = (season.pred + season.pred_lo) / 2
    scen = simulate(season, seed=seed)
    out = []
    for b in budgets:
        row = {}
        for name, (kind, arg) in strategies.items():
            try:
                r = best_roster(season, b, value=arg) if kind == "column" else \
                    cvar_roster(season, scen, b, alpha=CVAR_ALPHA, weight=arg)
            except ValueError:
                r = None
            row[name] = None if r is None else _summary(r)
        if row["expected"] is not None:
            out.append(dict(budget=int(b), **row))
    return out


def predictions_hash(results_dir):
    import hashlib
    from pathlib import Path
    return hashlib.sha256((Path(results_dir) / "predictions.csv").read_bytes()).hexdigest()


BUDGETS = [b * 1_000_000 for b in np.arange(5, 100.1, 2.5)]


def main():
    """python -m moneyballml.strategies --results results   (about 15 minutes; run after moneyballml.run)"""
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    pred = pd.read_csv(Path(a.results) / "predictions.csv")
    by_season = {}
    for y, g in pred.groupby("target_year"):
        print(f"  {y}", flush=True)
        by_season[int(y)] = season_rosters(g, BUDGETS)
    out = dict(scenarios=N_SCENARIOS, cvar_alpha=CVAR_ALPHA, predictions_sha256=predictions_hash(a.results),
               rosters=by_season, summary=backtest_summary(by_season))
    (Path(a.results) / "strategies.json").write_text(json.dumps(out))
    for season, s in out["summary"].items():
        print(season)
        for name, v in s.items():
            print(f"  {name:12s} mean {v['mean_actual']:6.1f}  worst {v['worst_actual']:6.1f}  "
                  f"below floor {v['below_floor']:3d}/{v['spots']}  beats expected at {v['beats_expected']}/{v['budgets']}")


def backtest_summary(rosters_by_season, strategies=STRATEGIES):
    """Mean and worst actual output, and players below their floor, per strategy and season."""
    out = {}
    for season, rosters in list(rosters_by_season.items()) + [("all", [r for rs in rosters_by_season.values() for r in rs])]:
        out[str(season)] = {}
        for name in strategies:
            rs = [r for r in rosters if r.get(name)]
            a = [r[name]["actual"] for r in rs]
            out[str(season)][name] = dict(
                budgets=len(rs), mean_actual=float(np.mean(a)), worst_actual=float(np.min(a)),
                below_floor=int(sum(r[name]["busts"] for r in rs)), spots=8 * len(rs),
                beats_expected=int(sum(r[name]["actual"] > r["expected"]["actual"] for r in rs)))
    return out


def season_wins(summary, base="expected"):
    """Season-level comparison: in how many seasons did each strategy's mean beat the base's?

    Rosters at nearby budgets share players, so budgets within a season are not independent;
    whole seasons are the more honest unit. Also returns the mean per-season gap and a two-sided
    sign-test p-value for the season wins (ties count as half).
    """
    from math import comb
    seasons = [k for k in summary if k != "all"]
    out = {}
    for name in summary["all"]:
        if name == base:
            continue
        gaps = [summary[y][name]["mean_actual"] - summary[y][base]["mean_actual"] for y in seasons]
        wins = sum(g > 0 for g in gaps) + 0.5 * sum(g == 0 for g in gaps)
        n, k = len(gaps), int(round(min(wins, len(gaps) - wins)))
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
        out[name] = dict(seasons=n, wins=wins, mean_gap=float(np.mean(gaps)), gaps=dict(zip(seasons, gaps)), sign_test_p=p)
    return out


def rolling_main(data_dir, results_dir):
    """Six-season version on the rolling-origin predictions (run moneyballml.backtest first)."""
    import json
    from pathlib import Path
    pred = pd.read_csv(Path(results_dir) / "backtest_predictions.csv")
    sal = pd.read_csv(Path(data_dir) / "Salaries.csv").groupby(["playerID", "yearID"], as_index=False).salary.sum()
    pred = pred.drop(columns=["target_salary"], errors="ignore").merge(
        sal.rename(columns={"yearID": "target_year", "salary": "target_salary"}),
                      on=["playerID", "target_year"], how="left")
    by_season, coverage = {}, {}
    for y, g in pred.groupby("target_year"):
        coverage[int(y)] = dict(hitters=len(g), with_salary=int(g.target_salary.notna().sum()))
        print(f"  {y}: {coverage[int(y)]['with_salary']} of {len(g)} hitters have a salary", flush=True)
        by_season[int(y)] = season_rosters(g, ROLLING_BUDGETS, ROLLING_STRATEGIES)
    summary = backtest_summary(by_season, ROLLING_STRATEGIES)
    out = dict(scenarios=N_SCENARIOS, cvar_alpha=CVAR_ALPHA, budgets=[int(b) for b in ROLLING_BUDGETS],
               salary_coverage=coverage, summary=summary, season_wins=season_wins(summary),
               rosters=by_season)
    (Path(results_dir) / "strategies_rolling.json").write_text(json.dumps(out))
    print(f"{'strategy':12s} {'mean RC':>8s} {'worst':>7s} {'below floor':>12s}  seasons beating expected  mean gap  sign p")
    for name, v in summary["all"].items():
        w = out["season_wins"].get(name)
        extra = "" if w is None else f"  {w['wins']:>4} of {w['seasons']}            {w['mean_gap']:+6.1f}   {w['sign_test_p']:.2f}"
        print(f"{name:12s} {v['mean_actual']:8.1f} {v['worst_actual']:7.1f} {v['below_floor']:5d}/{v['spots']:<5d}{extra}")


if __name__ == "__main__":
    import sys
    if "--rolling" in sys.argv:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--rolling", action="store_true")
        ap.add_argument("--data", default="data")
        ap.add_argument("--results", default="results")
        a = ap.parse_args()
        rolling_main(a.data, a.results)
    else:
        main()
