"""Efficiency metrics and past-only imputation of missing seasons."""
import numpy as np
import pandas as pd

from .marcel import marcel

TRADITIONAL = ["AVG", "HR", "RBI", "R", "SB"]
RATES = ["AVG", "OBP", "SLG", "OPS", "ISO", "BB_rate", "K_rate", "BABIP", "SecA", "RC_per_PA"]
VOLUME = ["G", "PA", "HR", "RBI", "R", "SB", "RC"]


def _div(a, b):
    return (a / b.replace(0, np.nan)).fillna(0.0)


def add_metrics(df):
    df = df.copy()
    singles = df.H - df["2B"] - df["3B"] - df.HR
    tb = singles + 2 * df["2B"] + 3 * df["3B"] + 4 * df.HR
    df["PA"] = df.AB + df.BB + df.HBP + df.SH + df.SF
    df["AVG"] = _div(df.H, df.AB)
    df["OBP"] = _div(df.H + df.BB + df.HBP, df.AB + df.BB + df.HBP + df.SF)
    df["SLG"] = _div(tb, df.AB)
    df["OPS"] = df.OBP + df.SLG
    df["ISO"] = df.SLG - df.AVG
    df["BB_rate"] = _div(df.BB, df.PA)
    df["K_rate"] = _div(df.SO, df.PA)
    df["BABIP"] = _div(df.H - df.HR, df.AB - df.SO - df.HR + df.SF)
    df["SecA"] = _div(tb - df.H + df.BB + df.SB - df.CS, df.AB)
    df["RC"] = _div((df.H + df.BB) * tb, df.AB + df.BB)  # basic Runs Created
    df["RC_per_PA"] = _div(df.RC, df.PA)
    return df


def build_panel(df):
    """One row per (player, season t); target is Runs Created in season t+1.

    Missed seasons inside a career are filled using EARLIER seasons only, so no
    future information leaks into a feature. Imputed rows feed the lag features
    but are never used as training rows or targets.
    """
    raw = df
    panel = _expand(add_metrics(df))
    panel = panel[panel.observed & panel.target_RC.notna()]
    # Marcel projection (a baseline to compare against, not a model feature).
    return panel.merge(marcel(raw), on=["playerID", "yearID"], how="left").reset_index(drop=True)


def player_features(df):
    """Feature rows for every observed season, with or without a next season.

    Used to predict seasons that have not happened yet (the prediction service). Built by the
    same code as the training panel, so a season gets identical features either way.
    """
    panel = _expand(add_metrics(df))
    return panel[panel.observed].reset_index(drop=True)


def _expand(df):
    """Per player: fill missed seasons from earlier ones only, then add lags and 3-season averages."""
    frames = []
    for pid, g in df.sort_values("yearID").groupby("playerID", sort=False):
        g = g.set_index("yearID")
        full = g.reindex(range(g.index.min(), g.index.max() + 1))
        observed = full.G.notna()
        full["imputed"] = (~observed).astype(int)
        for c in RATES:
            full[c] = full[c].ffill()
        for c in VOLUME:  # a missed season counts as zero playing time
            full[c] = full[c].fillna(0)
        full["playerID"] = pid
        full["birthYear"] = full.birthYear.ffill()
        full["age"] = full.index - full.birthYear
        full["seasons_seen"] = observed.cumsum()
        full["missed_to_date"] = full.imputed.cumsum()
        full["games_missed"] = (162 - full.G).clip(lower=0)  # playing-time proxy, NOT injury data
        for c in RATES + VOLUME:
            full[f"{c}_lag1"] = full[c].shift(1).fillna(full[c])
            full[f"{c}_avg3"] = full[c].rolling(3, min_periods=1).mean()
        full["target_year"] = full.index + 1
        full["target_RC"] = full.RC.where(observed).shift(-1)
        full["target_salary"] = full.salary.shift(-1)
        full["observed"] = observed
        frames.append(full.rename_axis("yearID").reset_index())
    return pd.concat(frames, ignore_index=True)


def hitters(panel, min_pa=100):
    """Position players with a meaningful sample in season t (drops most pitchers)."""
    return panel[panel.POS.notna() & (panel.PA >= min_pa)].reset_index(drop=True)


def feature_columns():
    base = RATES + VOLUME
    return (base + [f"{c}_lag1" for c in base] + [f"{c}_avg3" for c in base]
            + ["age", "seasons_seen", "missed_to_date", "games_missed"])
