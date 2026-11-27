"""Aging curves by the delta method.

For every player with qualifying back-to-back seasons (age a, then a+1), take the change in
Runs Created per 600 PA, weighted by the harmonic mean of the two seasons' PA. Chaining the average
change from age to age gives the curve. Players who decline and leave the league never get a
second season, so the delta method understates decline (survivor bias); see the README.
"""
import numpy as np
import pandas as pd

from .features import add_metrics

GROUPS = {"All hitters": None, "Catchers": ["C"], "Infielders": ["1B", "2B", "3B", "SS"], "Outfielders": ["OF"]}


def season_pairs(raw, min_pa=100):
    df = add_metrics(raw)
    df = df[df.POS.notna() & (df.PA >= min_pa)].copy()
    df["age"] = df.yearID - df.birthYear
    df["rc600"] = 600 * df.RC_per_PA
    nxt = df[["playerID", "yearID", "rc600", "PA"]].copy()
    nxt["yearID"] -= 1
    pairs = df.merge(nxt, on=["playerID", "yearID"], suffixes=("", "_next"))
    pairs["delta"] = pairs.rc600_next - pairs.rc600
    pairs["w"] = 2 / (1 / pairs.PA + 1 / pairs.PA_next)
    return pairs


def curve(pairs, ages=range(21, 39), min_pairs=20):
    rows, level = [], 0.0
    for a in ages:
        g = pairs[pairs.age == a]
        if len(g) < min_pairs:
            continue
        d = float(np.average(g.delta, weights=g.w))
        rows.append(dict(age=int(a), to_age=int(a + 1), delta=d, pairs=int(len(g))))
    if not rows:
        return dict(points=[], peak_age=None)
    # Level at each age, relative to the youngest age with enough data.
    pts = [dict(age=rows[0]["age"], level=0.0, pairs=rows[0]["pairs"])]
    for r in rows:
        if pts[-1]["age"] != r["age"]:  # a gap in ages: stop chaining rather than invent a step
            break
        level += r["delta"]
        pts.append(dict(age=r["to_age"], level=level, pairs=r["pairs"]))
    peak = max(pts, key=lambda p: p["level"])
    for p in pts:
        p["vs_peak"] = p["level"] - peak["level"]
    return dict(points=pts, peak_age=peak["age"], steps=rows)


def aging_curves(raw):
    pairs = season_pairs(raw)
    out = {}
    for name, positions in GROUPS.items():
        p = pairs if positions is None else pairs[pairs.POS.isin(positions)]
        out[name] = dict(curve(p, min_pairs=20 if positions is None else 12), total_pairs=int(len(p)))
    return out
