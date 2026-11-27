"""Load Lahman CSVs and build one row per player-season."""
from pathlib import Path
import pandas as pd

COUNTS = ["G", "AB", "R", "H", "2B", "3B", "HR", "RBI", "SB", "CS", "BB", "SO", "IBB", "HBP", "SH", "SF", "GIDP"]
POSITIONS = ["C", "1B", "2B", "3B", "SS", "OF"]


def load(data_dir, first=2007, last=2016):
    d = Path(data_dir)
    missing = [f for f in ("Batting.csv", "People.csv", "Salaries.csv", "Fielding.csv") if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"Put these Lahman files in {d}/: {', '.join(missing)}")
    bat = pd.read_csv(d / "Batting.csv")
    bat = bat[bat.yearID.between(first, last)]
    # Traded players have one row per team stint: add the stints together.
    bat = bat.groupby(["playerID", "yearID"], as_index=False)[COUNTS].sum()

    people = pd.read_csv(d / "People.csv", usecols=["playerID", "birthYear"])
    sal = pd.read_csv(d / "Salaries.csv").groupby(["playerID", "yearID"], as_index=False).salary.sum()

    fld = pd.read_csv(d / "Fielding.csv")
    fld = fld[fld.yearID.between(first, last)].copy()
    fld["POS"] = fld.POS.replace({"LF": "OF", "CF": "OF", "RF": "OF"})
    fld = fld[fld.POS.isin(POSITIONS)]
    pos = fld.groupby(["playerID", "yearID", "POS"], as_index=False).G.sum()
    pos = pos.sort_values(["G", "POS"], ascending=[False, True]).drop_duplicates(["playerID", "yearID"])

    return (bat.merge(people, on="playerID", how="left")
               .merge(sal, on=["playerID", "yearID"], how="left")
               .merge(pos[["playerID", "yearID", "POS"]], on=["playerID", "yearID"], how="left"))
