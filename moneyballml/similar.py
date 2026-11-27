"""Historical player similarity (descriptive, not a forecast).

For a hitter in season t, find the k nearest player-seasons from EARLIER seasons whose next
season is already known, on standardised: age, OBP, ISO, walk rate, strikeout rate, BABIP,
Runs Created per PA, and its change from the previous season. Shows what those comparable
players did next. Similar players are a reference point; they do not determine the outcome.
"""
import numpy as np
import pandas as pd

FEATURES = ["age", "OBP", "ISO", "BB_rate", "K_rate", "BABIP", "RC_per_PA", "RC_per_PA_trend"]


def _frame(panel):
    df = panel.copy()
    df["RC_per_PA_trend"] = df.RC_per_PA - df.RC_per_PA_lag1
    return df


def similar_players(panel, queries, k=5):
    """For each query row, return its k most similar earlier player-seasons."""
    df = _frame(panel)
    q = _frame(queries)
    out = {}
    for year in sorted(q.target_year.unique()):
        # Comparable seasons must have their outcome (season t+1) known before the query season t.
        pool = df[df.target_year < year]
        mu, sd = pool[FEATURES].mean(), pool[FEATURES].std().replace(0, 1)
        P = ((pool[FEATURES] - mu) / sd).to_numpy()
        qy = q[q.target_year == year]
        Q = ((qy[FEATURES] - mu) / sd).to_numpy()
        for row, vec in zip(qy.itertuples(), Q):
            d = np.sqrt(((P - vec) ** 2).sum(axis=1))
            d[pool.playerID.to_numpy() == row.playerID] = np.inf  # not the player himself
            idx = np.argsort(d)[:k]
            comps = pool.iloc[idx]
            out[(row.playerID, int(row.target_year))] = [
                dict(id=c.playerID, season=int(c.yearID), age=int(c.age), distance=float(dist),
                     rc=float(c.RC), rc_next=float(c.target_RC), pa=int(c.PA))
                for c, dist in zip(comps.itertuples(), d[idx])
            ]
    return out


def comp_forecast(query, comps):
    """A comps-only forecast: the query's own RC times the comps' average next/this ratio."""
    ratios = [c["rc_next"] / c["rc"] for c in comps if c["rc"] > 0]
    return float(query.RC * np.mean(ratios)) if ratios else np.nan
