"""Salary forecasting: predict a hitter's salary in season t+1 from information available after season t.

Why: the roster experiments price players at their actual target-season salary, which a real front office
does not know when it builds a roster. Previous-season salary is a poor stand-in (salaries rise, especially for
improving young players). This model forecasts the coming season's salary so roster selection can use only
information available beforehand.

Inputs (all known before season t+1):
- salary in season t (log; missing for players without one, handled natively by the model)
- service: seasons since MLB debut, from People.debut. Pay follows MLB's service-time rules: close to the
  league minimum for about three years, then salary arbitration, then free agency after about six.
- age, playing time and performance in season t and the 3-season average (PA, games, Runs Created, HR, OPS)
- fielding position
- the league minimum salary for season t+1 (set in advance by the collective bargaining agreement)

Model: histogram gradient boosting on the log change from a base salary (last season's, or the league minimum
if none). Predicting the change, rather than the salary itself, keeps "no change" as the default for players under
multi-year contracts, while learning the step-like raises of arbitration and free agency. Evaluated out of time, like the performance model: each test season is predicted by
a model trained only on earlier target seasons. Baseline: previous-season salary, or the league minimum if none.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

POSITIONS = ["C", "1B", "2B", "3B", "SS", "OF"]
FEATURES = ["log_salary_t", "has_salary_t", "service", "age", "PA", "G", "RC", "RC_avg3", "HR", "OPS",
            "PA_avg3", "seasons_seen", "missed_to_date", "pos_code", "log_min_next"]


def league_minimum(salaries):
    return salaries.groupby("yearID").salary.min()


def salary_frame(panel, people, salaries):
    """Add salary-model features to a player-season panel (one row per player and season t)."""
    df = panel.copy()
    debut = pd.to_datetime(people.set_index("playerID").debut, errors="coerce").dt.year
    df["service"] = df.yearID - df.playerID.map(debut) + 1
    sal = salaries.groupby(["playerID", "yearID"]).salary.sum()
    df["salary_t"] = [sal.get((p, int(y)), np.nan) for p, y in zip(df.playerID, df.yearID)]
    df["target_salary"] = [sal.get((p, int(y)), np.nan) for p, y in zip(df.playerID, df.target_year)]
    df["has_salary_t"] = df.salary_t.notna().astype(int)
    df["log_salary_t"] = np.log(df.salary_t)
    minimum = league_minimum(salaries)
    df["min_next"] = df.target_year.map(minimum)
    df["log_min_next"] = np.log(df.min_next)
    df["pos_code"] = df.POS.map({p: i for i, p in enumerate(POSITIONS)})
    return df


def model(seed=0):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                         l2_regularization=1.0, categorical_features=[FEATURES.index("pos_code")],
                                         random_state=seed)


def _base(df):
    return df.salary_t.fillna(df.min_next)


def forecast(frame, years):
    """Out-of-time forecasts: for each target season Y, train on target seasons before Y."""
    out = []
    for y in years:
        train = frame[(frame.target_year < y) & frame.target_salary.notna()]
        test = frame[frame.target_year == y].copy()
        # Predict the change from a base (last season's salary, or the league minimum if none), so that
        # "no change" (a player still under the same contract) is the model's natural default.
        m = model().fit(train[FEATURES], np.log(train.target_salary) - np.log(_base(train)))
        test["salary_naive"] = _base(test)
        test["salary_forecast"] = test.salary_naive * np.exp(m.predict(test[FEATURES]))
        out.append(test[["playerID", "target_year", "salary_forecast", "salary_naive", "salary_t", "target_salary", "service"]])
    return pd.concat(out, ignore_index=True)


def errors(actual, pred):
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    rel = np.abs(p - a) / a
    return dict(rows=int(len(a)), median_abs_pct_error=float(100 * np.median(rel)), within_25pct=float(100 * np.mean(rel <= 0.25)),
                mae_millions=float(np.mean(np.abs(p - a)) / 1e6), log_rmse=float(np.sqrt(np.mean((np.log(p) - np.log(a)) ** 2))),
                median_ratio=float(np.median(p / a)))


def evaluate(fc):
    """Forecast vs previous-season salary, per season, pooled, and by service band."""
    known = fc[fc.target_salary.notna()]
    res = {"pooled": {"forecast": errors(known.target_salary, known.salary_forecast),
                      "previous salary": errors(known.target_salary, known.salary_naive)}}
    for y, g in known.groupby("target_year"):
        res[str(int(y))] = {"forecast": errors(g.target_salary, g.salary_forecast), "previous salary": errors(g.target_salary, g.salary_naive)}
    bands = pd.cut(known.service, [0, 3, 6, 40], labels=["1-3 seasons (pre-arbitration)", "4-6 (arbitration)", "7+ (free-agency eligible)"])
    res["by_service"] = {str(b): {"forecast": errors(g.target_salary, g.salary_forecast), "previous salary": errors(g.target_salary, g.salary_naive)}
                         for b, g in known.groupby(bands, observed=True)}
    return res


def load_inputs(data_dir):
    d = Path(data_dir)
    people = pd.read_csv(d / "People.csv", usecols=["playerID", "debut"])
    salaries = pd.read_csv(d / "Salaries.csv")
    return people, salaries
