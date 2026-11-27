"""Small FAKE Lahman-style files for tests and CI. Nothing produced from them is a project result."""
from pathlib import Path

import numpy as np
import pandas as pd

from .data import COUNTS, POSITIONS


def write_fake_lahman(path, n=120, seed=0):
    """Write Batting, Salaries, Fielding and People CSVs for n fake players, 2007-2016."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    bat, sal, fld = [], [], []
    for i in range(n):
        for y in range(2007, 2017):
            if rng.random() < 0.1:
                continue
            ab = int(rng.integers(100, 600))
            h = int(ab * rng.uniform(.2, .32))
            row = dict.fromkeys(COUNTS, 3)
            row.update(playerID=f"p{i}", yearID=y, G=ab // 4, AB=ab, H=h, BB=ab // 10, SO=ab // 5)
            row.update({"2B": h // 5, "3B": 1, "HR": h // 8})
            bat.append(row)
            sal.append(dict(playerID=f"p{i}", yearID=y, salary=int(rng.integers(5, 100)) * 100000))
            fld.append(dict(playerID=f"p{i}", yearID=y, POS=POSITIONS[i % 6], G=50))
    pd.DataFrame(bat).to_csv(path / "Batting.csv", index=False)
    pd.DataFrame(sal).to_csv(path / "Salaries.csv", index=False)
    pd.DataFrame(fld).to_csv(path / "Fielding.csv", index=False)
    pd.DataFrame({"playerID": [f"p{i}" for i in range(n)], "birthYear": 1985}).to_csv(path / "People.csv", index=False)
