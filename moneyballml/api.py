"""MoneyballML prediction service.

    uvicorn moneyballml.api:app --port 8000          (after python -m moneyballml.run)

Open http://localhost:8000/docs for interactive documentation.
Reads results/model.joblib and results/predictions.csv; set MONEYBALL_RESULTS to use another folder.

Endpoints
  GET  /health                      service and model status
  GET  /model                       model, training seasons, test error, library versions
  POST /predict                     project next season from a player's batting lines
  GET  /projections                 held-out projections (filter by season, position)
  GET  /players/{player_id}         one player's held-out projections
  POST /roster                      best roster for a season and budget
"""
import os
from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from .optimize import SLOTS, best_roster
from .serving import Predictor

app = FastAPI(title="MoneyballML", version="1.0",
              description="Next-season Runs Created projections for MLB hitters, with 80% ranges and SHAP explanations.")
Position = Literal["C", "1B", "2B", "3B", "SS", "OF"]


def results_dir():
    return Path(os.environ.get("MONEYBALL_RESULTS", "results"))


@lru_cache(maxsize=1)
def predictor():
    path = results_dir() / "model.joblib"
    if not path.exists():
        raise HTTPException(503, f"No model at {path}. Run python -m moneyballml.run first.")
    return Predictor(path)


@lru_cache(maxsize=1)
def projections():
    path = results_dir() / "predictions.csv"
    if not path.exists():
        raise HTTPException(503, f"No projections at {path}. Run python -m moneyballml.run first.")
    return pd.read_csv(path)


def _clean(records):
    return [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in records]


PUBLIC_COLS = {"playerID": "player_id", "POS": "position", "target_year": "season", "age": "age_last_season",
               "pred": "projected_runs_created", "pred_lo": "range_low", "pred_hi": "range_high",
               "marcel_RC": "marcel", "var": "above_replacement", "target_salary": "salary", "target_RC": "actual_runs_created"}


def _public(df):
    cols = [c for c in PUBLIC_COLS if c in df]
    return _clean(df[cols].rename(columns=PUBLIC_COLS).round(2).to_dict("records"))


class Season(BaseModel):
    model_config = ConfigDict(populate_by_name=True, json_schema_extra={"example": {
        "yearID": 2015, "G": 152, "AB": 575, "R": 104, "H": 172, "2B": 32, "3B": 3, "HR": 41, "RBI": 90,
        "SB": 11, "CS": 7, "BB": 92, "SO": 158, "IBB": 14, "HBP": 10, "SH": 0, "SF": 5, "GIDP": 11}})
    yearID: int = Field(..., ge=1871, le=2100)
    G: int = Field(..., ge=0)
    AB: int = Field(..., ge=0)
    R: int = 0
    H: int = Field(..., ge=0)
    doubles: int = Field(0, alias="2B", ge=0)
    triples: int = Field(0, alias="3B", ge=0)
    HR: int = Field(0, ge=0)
    RBI: int = 0
    SB: int = 0
    CS: int = 0
    BB: int = Field(0, ge=0)
    SO: int = Field(0, ge=0)
    IBB: int = 0
    HBP: int = 0
    SH: int = 0
    SF: int = 0
    GIDP: int = 0


class PredictRequest(BaseModel):
    birth_year: int = Field(..., ge=1840, le=2100)
    position: Position
    seasons: List[Season] = Field(..., min_length=1, description="Batting lines up to the last completed season, oldest first. "
                                  "Training used every season from 2007 on; up to three are used for lags and averages.")


class RosterRequest(BaseModel):
    season: int
    budget: float = Field(..., gt=0, description="Salary cap in dollars")
    strategy: Literal["expected", "floor"] = "expected"


@app.get("/health")
def health():
    ok = (results_dir() / "model.joblib").exists()
    return {"status": "ok" if ok else "no model", "model_loaded": ok}


@app.get("/model")
def model_info():
    return predictor().info


@app.post("/predict")
def predict(req: PredictRequest):
    seasons = [s.model_dump(by_alias=True) for s in req.seasons]
    years = [s["yearID"] for s in seasons]
    if len(set(years)) != len(years):
        raise HTTPException(422, "Each season may appear only once (add stints together).")
    for s in seasons:
        if s["H"] > s["AB"]:
            raise HTTPException(422, f"{s['yearID']}: hits exceed at-bats.")
        if s["2B"] + s["3B"] + s["HR"] > s["H"]:
            raise HTTPException(422, f"{s['yearID']}: extra-base hits exceed hits.")
    return predictor().predict_history(seasons, req.birth_year, req.position)


@app.get("/projections")
def list_projections(season: Optional[int] = None, position: Optional[Position] = None,
                     limit: int = Query(50, ge=1, le=1000)):
    df = projections()
    if season is not None:
        df = df[df.target_year == season]
    if position is not None:
        df = df[df.POS == position]
    return _public(df.sort_values("pred", ascending=False).head(limit))


@app.get("/players/{player_id}")
def player(player_id: str):
    df = projections()
    rows = df[df.playerID == player_id]
    if rows.empty:
        raise HTTPException(404, f"No held-out projection for {player_id}.")
    return _public(rows.sort_values("target_year"))


@app.post("/roster")
def roster(req: RosterRequest):
    df = projections()
    season = df[df.target_year == req.season]
    if season.empty:
        raise HTTPException(404, f"No projections for season {req.season}.")
    value = "pred" if req.strategy == "expected" else "pred_lo"
    try:
        r = best_roster(season, req.budget, value=value)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return dict(season=req.season, budget=req.budget, strategy=req.strategy, slots=SLOTS,
                cost=float(r.target_salary.sum()), projected_runs_created=float(r.pred.sum()),
                players=_public(r.sort_values("POS")))
