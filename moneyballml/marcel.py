"""Marcel: the standard public baseline projection (Tom Tango's "Marcel the Monkey").

For each hitter-season t it projects Runs Created in t+1 from seasons t, t-1, t-2 only:
1. Weight the three seasons 5/4/3 and turn each component (AB, H, 2B, 3B, HR, BB) into a rate per PA.
2. Regress toward the league: add 1200 PA of league-average production, using the league rates
   of the same seasons with the same weights.
3. Age: rates of hitting events (H, 2B, 3B, HR, BB) rise 0.6% per year under 29 and fall 0.3%
   per year over 29, using age in the projected season.
4. Playing time: PA = 0.5 * PA(t) + 0.1 * PA(t-1) + 200.
5. Rebuild projected counts and compute basic Runs Created from them.

League rates come from position players only (rows with a fielding position).
A season with no batting row counts as 0 PA. Nothing from t+1 or later is used.
"""
import numpy as np
import pandas as pd

WEIGHTS = (5, 4, 3)
REGRESS_PA = 1200
STATS = ["AB", "H", "2B", "3B", "HR", "BB"]
AGED = ["H", "2B", "3B", "HR", "BB"]
PEAK_AGE = 29


def _pa(df):
    return df.AB + df.BB + df.HBP + df.SH + df.SF


def marcel(raw):
    """Return playerID, yearID, marcel_RC (projection for yearID + 1)."""
    df = raw.copy()
    df["PA"] = _pa(df)
    lg = df[df.POS.notna()].groupby("yearID")[STATS + ["PA"]].sum()
    lg_rate = lg[STATS].div(lg.PA.replace(0, np.nan), axis=0)

    keys = df[["playerID", "yearID"]]
    num = {s: np.zeros(len(df)) for s in STATS}
    lg_num = {s: np.zeros(len(df)) for s in STATS}
    den = np.zeros(len(df))
    pa_by_lag = []
    for k, w in enumerate(WEIGHTS):
        past = df[["playerID", "yearID", "PA"] + STATS].copy()
        past["yearID"] += k
        m = keys.merge(past, on=["playerID", "yearID"], how="left").fillna(0)
        rates = lg_rate.reindex(df.yearID.to_numpy() - k).fillna(0).to_numpy()
        pa = m.PA.to_numpy(float)
        pa_by_lag.append(pa)
        den += w * pa
        for j, s in enumerate(STATS):
            num[s] += w * m[s].to_numpy(float)
            lg_num[s] += w * pa * rates[:, j]

    current = lg_rate.reindex(df.yearID.to_numpy()).to_numpy()
    age = (df.yearID + 1 - df.birthYear).to_numpy(float)
    age_mult = np.where(age > PEAK_AGE, 1 + (PEAK_AGE - age) * 0.003, 1 + (PEAK_AGE - age) * 0.006)
    age_mult = np.nan_to_num(age_mult, nan=1.0)
    proj_pa = 0.5 * pa_by_lag[0] + 0.1 * pa_by_lag[1] + 200

    counts = {}
    for j, s in enumerate(STATS):
        # League rate for the regression: this player's own season mix, or the current season if no PA.
        lg_r = np.where(den > 0, lg_num[s] / np.where(den > 0, den, 1), current[:, j])
        rate = (num[s] + REGRESS_PA * lg_r) / (den + REGRESS_PA)
        if s in AGED:
            rate = rate * age_mult
        counts[s] = rate * proj_pa

    tb = counts["H"] + counts["2B"] + 2 * counts["3B"] + 3 * counts["HR"]
    rc = (counts["H"] + counts["BB"]) * tb / (counts["AB"] + counts["BB"])
    return pd.DataFrame({"playerID": df.playerID.to_numpy(), "yearID": df.yearID.to_numpy(), "marcel_RC": rc})
