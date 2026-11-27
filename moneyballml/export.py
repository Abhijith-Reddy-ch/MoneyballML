"""Bundle pipeline results into app/data.js for the dashboard.

python -m moneyballml.export --data data --results results --app app
Run moneyballml.run first: this reads its outputs and does not retrain anything.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .strategies import BUDGETS, STRATEGIES, predictions_hash, season_rosters

# Without results/strategies.json (python -m moneyballml.strategies), only the fast strategies are built.
FAST = {k: v for k, v in STRATEGIES.items() if v[0] == "column"}


def _num(x, nd=2):
    return None if pd.isna(x) else round(float(x), nd)


def _games(data_dir):
    """Games played per (player, season), all stints added together."""
    bat = pd.read_csv(Path(data_dir) / "Batting.csv", usecols=["playerID", "yearID", "G"])
    g = bat.groupby(["playerID", "yearID"]).G.sum()
    return {k: int(v) for k, v in g.items()}


def _history(data_dir, res, people, games):
    """Six-season rolling predictions (made with earlier seasons only) for the history simulator."""
    f = res / "backtest_predictions.csv"
    if not f.exists():
        return None
    h = pd.read_csv(f)
    sal = pd.read_csv(Path(data_dir) / "Salaries.csv").groupby(["playerID", "yearID"]).salary.sum()
    names = dict(zip(people.playerID, people.name.str.strip()))
    rows = []
    for r in h.itertuples():
        rows.append(dict(id=r.playerID, name=names.get(r.playerID, r.playerID), pos=r.POS, year=int(r.target_year),
                         age=_num(r.age, 0), g=games.get((r.playerID, int(r.target_year) - 1)), rc=_num(r.RC, 1),
                         pred=_num(r.pred, 1), lo=_num(r.pred_lo, 1), hi=_num(r.pred_hi, 1),
                         boost=_num(getattr(r, "boosted_pred", np.nan), 1), marcel=_num(r.marcel_RC, 1),
                         trad=_num(r.traditional_pred, 1), actual=_num(r.target_RC, 1),
                         salary=_num(sal.get((r.playerID, int(r.target_year)), np.nan), 0)))
    return rows


def _playground(data_dir, res, pred):
    """The primary Ridge model and each held-out player's season-t stat line, so the dashboard can
    recompute projections and their exact SHAP explanations in the browser as stats are edited."""
    import joblib
    from .data import COUNTS, load
    from .features import build_panel, feature_columns
    mfile = res / "model.joblib"
    if not mfile.exists():
        return None
    b = joblib.load(mfile)
    pipe, cols = b["ridge"], b["ridge_features"]
    if cols != feature_columns():
        return None
    raw = load(data_dir)
    first = raw.groupby("playerID").yearID.min()
    panel = build_panel(raw)
    keys = set(zip(pred.playerID, pred.target_year))
    panel = panel[[k in keys for k in zip(panel.playerID, panel.target_year)]]
    rows = {}
    for d in panel.to_dict("records"):  # not itertuples: it renames columns such as "2B"
        rows[f"{d['playerID']}|{int(d['target_year'])}"] = dict(
            x=[round(float(d[c]), 6) for c in cols],
            raw={c: int(d[c]) for c in COUNTS},
            k=int(min(3, d["yearID"] - first[d["playerID"]] + 1)))  # seasons in the 3-season average window
    return dict(features=cols, mean=[float(v) for v in pipe[0].mean_], scale=[float(v) for v in pipe[0].scale_],
                coef=[float(v) for v in pipe[-1].coef_], intercept=float(pipe[-1].intercept_),
                alpha=float(pipe[-1].alpha), players=rows)


def build(data_dir, results_dir):
    res = Path(results_dir)
    metrics = json.loads((res / "metrics.json").read_text())
    pred = pd.read_csv(res / "predictions.csv")
    people = pd.read_csv(Path(data_dir) / "People.csv", usecols=["playerID", "nameFirst", "nameLast"])
    people["name"] = people.nameFirst.fillna("") + " " + people.nameLast.fillna("")
    pred = pred.merge(people[["playerID", "name"]], on="playerID", how="left")
    pred["name"] = pred.name.str.strip().fillna(pred.playerID)

    games = _games(data_dir)
    pred["G"] = [games.get((p_, int(y) - 1)) for p_, y in zip(pred.playerID, pred.target_year)]
    players = [dict(id=r.playerID, name=r.name, pos=r.POS, year=int(r.target_year), age=_num(r.age, 0), g=_num(r.G, 0),
                    pa=int(r.PA), rc=_num(r.RC, 1), ops=_num(r.OPS, 3), pred=_num(r.pred, 1),
                    trad=_num(r.traditional_pred, 1), marcel=_num(r.marcel_RC, 1),
                    boost=_num(getattr(r, "boosted_pred", np.nan), 1),
                    lo=_num(r.pred_lo, 1), hi=_num(r.pred_hi, 1), salary=_num(r.target_salary, 0),
                    actual=_num(r.target_RC, 1),
                    **({} if "var" not in pred else dict(repl=_num(r.repl, 1), var=_num(r.var, 1),
                                                         var_floor=_num(r.var_floor, 1), var_per_m=_num(r.var_per_m, 2))))
               for r in pred.itertuples()]

    ins = res / "insights.json"  # SHAP, aging, similarity; optional
    insights = json.loads(ins.read_text()) if ins.exists() else None
    if insights:
        names = dict(zip(people.playerID, people.name.str.strip()))
        ids = {c["id"] for comps in insights["similar"]["players"].values() for c in comps}
        insights["names"] = {i: names.get(i, i) for i in ids}
        for p in insights["shap"]["players"].values():  # trim for size
            p["contributions"] = [dict(f=c["feature"], v=round(c["value"], 3), s=round(c["shap"], 2)) for c in p["contributions"]]
            p["other"] = round(p["other"], 2)
            p.pop("base", None)
        for comps in insights["similar"]["players"].values():
            for c in comps:
                c.update(distance=round(c["distance"], 2), rc=round(c["rc"], 1), rc_next=round(c["rc_next"], 1))

    last = max(metrics["test_seasons"])
    strat_file = res / "strategies.json"
    st = json.loads(strat_file.read_text()) if strat_file.exists() else None
    if st and st.get("predictions_sha256") != predictions_hash(res):
        print("strategies.json is out of date (predictions changed): rerun python -m moneyballml.strategies")
        st = None
    if st:
        rosters, strategy_summary = st["rosters"][str(last)], st["summary"]
        strategy_info = dict(scenarios=st["scenarios"], cvar_alpha=st["cvar_alpha"])
    else:
        rosters = season_rosters(pred[pred.target_year == last], BUDGETS, FAST)
        strategy_summary, strategy_info = None, None
    models_file = res / "models.json"  # from moneyballml.compare; optional
    roll_file = res / "strategies_rolling.json"  # from moneyballml.strategies --rolling; optional
    rolling = None
    if roll_file.exists():
        r = json.loads(roll_file.read_text())
        rolling = {k: r[k] for k in ("summary", "season_wins", "budgets", "salary_coverage", "scenarios", "cvar_alpha")}

    history = _history(data_dir, res, people, games)
    playground = _playground(data_dir, res, pred)
    an = res / "analysis.json"  # from moneyballml.analysis; optional
    analysis = json.loads(an.read_text()) if an.exists() else None
    bt = res / "backtest.json"  # from moneyballml.backtest; optional
    return dict(metrics=metrics, players=players, roster_season=int(last), rosters=rosters,
                strategies=[k for k in STRATEGIES if all(k in r for r in rosters)],
                strategy_summary=strategy_summary, strategy_info=strategy_info,
                models=json.loads(models_file.read_text()) if models_file.exists() else None,
                strategies_rolling=rolling, history=history, analysis=analysis, playground=playground,
                backtest=json.loads(bt.read_text()) if bt.exists() else None, insights=insights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--app", default="app")
    a = ap.parse_args()
    payload = build(a.data, a.results)
    out = Path(a.app) / "data.js"
    out.write_text("window.MONEYBALL = " + json.dumps(payload, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"Wrote {out} ({len(payload['players'])} players, {len(payload['rosters'])} budgets)")


if __name__ == "__main__":
    main()
