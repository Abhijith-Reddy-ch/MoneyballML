"""Save the trained models to one file and predict from raw batting lines.

`python -m moneyballml.run` writes results/model.joblib. The prediction service (api.py) loads it.
A prediction for season t+1 needs the player's batting lines up to season t; features are built by
the same code as training (features.player_features), so the service and the pipeline agree.
"""
import datetime as dt
import platform

import joblib
import numpy as np
import pandas as pd

from .data import COUNTS
from .explain import explain_linear
from .features import player_features
from .model import predict_interval

BUNDLE_VERSION = 1
MIN_PA = 100  # the model was trained on hitters with 100+ PA in season t


def library_versions():
    import scipy
    import sklearn
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                scikit_learn=sklearn.__version__, scipy=scipy.__version__, joblib=joblib.__version__)


def save_bundle(path, report, models):
    joblib.dump(dict(
        bundle_version=BUNDLE_VERSION,
        created=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        libraries=library_versions(),
        report=report,
        ridge=models["ridge"], ridge_features=models["ridge_features"],
        boosted=models["boosted"], boosted_features=models["boosted_features"],
        interval_models=models["interval_models"], interval_shift=models["interval_shift"],
    ), path, compress=3)


class Predictor:
    def __init__(self, path):
        b = joblib.load(path)
        if b.get("bundle_version") != BUNDLE_VERSION:
            raise ValueError(f"{path}: unsupported model bundle version {b.get('bundle_version')}")
        self.b = b

    @property
    def info(self):
        r = self.b["report"]
        return dict(model=r.get("primary", "Ridge"), ridge_alpha=r.get("ridge_alpha"), created=self.b["created"],
                    trained_on_target_seasons_before=min(r["test_seasons"]), test_seasons=r["test_seasons"],
                    test_rmse=r["test_rmse"], interval=dict((k, r["interval"][k]) for k in ("nominal_pct", "coverage_pct", "method")),
                    n_features=len(self.b["ridge_features"]), libraries=self.b["libraries"])

    def predict_features(self, X, explain_top=0):
        """X: feature rows (DataFrame). Returns a DataFrame with pred, pred_lo, pred_hi (+ explanations)."""
        b = self.b
        pred = b["ridge"].predict(X[b["ridge_features"]])
        lo, hi = predict_interval(b["interval_models"], X[b["boosted_features"]], pred, b["interval_shift"])
        out = pd.DataFrame({"pred": pred, "pred_lo": lo, "pred_hi": hi}, index=X.index)
        if explain_top:
            _, rows, base = explain_linear(b["ridge"], X[b["ridge_features"]], top=explain_top)
            out["base"] = base
            out["contributions"] = [r["contributions"] for r in rows]
            out["other"] = [r["other"] for r in rows]
        return out

    def predict_history(self, seasons, birth_year, position, explain_top=6):
        """Predict the season after the last one in `seasons` (list of dicts with yearID and batting counts)."""
        raw = pd.DataFrame(seasons)
        for c in COUNTS:
            raw[c] = raw.get(c, 0)
        raw = raw.fillna({c: 0 for c in COUNTS})
        raw["playerID"], raw["birthYear"], raw["POS"], raw["salary"] = "query", birth_year, position, np.nan
        feats = player_features(raw).sort_values("yearID")
        row = feats.iloc[[-1]]
        res = self.predict_features(row, explain_top=explain_top).iloc[0]
        warnings = []
        if row.PA.iloc[0] < MIN_PA:
            warnings.append(f"Last season has {int(row.PA.iloc[0])} plate appearances; the model was trained on {MIN_PA}+.")
        if position not in ("C", "1B", "2B", "3B", "SS", "OF"):
            warnings.append("Position is not one of C, 1B, 2B, 3B, SS, OF; the model was trained on position players.")
        years = sorted(int(y) for y in raw.yearID)
        if years != list(range(years[0], years[-1] + 1)):
            warnings.append("Missing seasons were filled from earlier seasons, as in training.")
        return dict(
            season=int(row.yearID.iloc[0]) + 1, based_on_seasons=years,
            projected_runs_created=float(res.pred), range_80=[float(res.pred_lo), float(res.pred_hi)],
            explanation=dict(base=float(res.base), contributions=res.contributions, other=float(res.other)) if explain_top else None,
            warnings=warnings,
        )
