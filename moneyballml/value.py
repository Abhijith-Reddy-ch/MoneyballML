"""Value above positional replacement level.

Replacement level is what a team can get for close to nothing: here, the average predicted
Runs Created of the players ranked just below the league's starters at each position
(30 teams: ranks 31-45 at C, 1B, 2B, 3B and SS; 91-135 in the outfield). It is computed from
predictions for the same target season, so it uses no outcomes.
"""
import pandas as pd

from .optimize import SLOTS

TEAMS = 30


def replacement_levels(season, value="pred"):
    levels = {}
    for pos, n in SLOTS.items():
        ranked = season[season.POS == pos][value].sort_values(ascending=False).to_numpy()
        lo, hi = TEAMS * n, int(TEAMS * n * 1.5)
        band = ranked[lo:hi] if len(ranked) > lo else ranked[-max(1, len(ranked) // 4):]
        levels[pos] = float(band.mean())
    return levels


def add_value(test):
    """Adds repl, var (pred above replacement), var_floor (floor above replacement), var_per_m."""
    frames = []
    for year, season in test.groupby("target_year"):
        levels = replacement_levels(season)
        s = season.copy()
        s["repl"] = s.POS.map(levels)
        s["var"] = s.pred - s.repl
        s["var_floor"] = s.pred_lo - s.repl
        s["var_per_m"] = s["var"] / (s.target_salary / 1e6)
        frames.append(s)
    return pd.concat(frames).loc[test.index]
