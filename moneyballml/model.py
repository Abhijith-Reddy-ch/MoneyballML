"""Primary model (Ridge), boosted trees and baselines with season-ordered CV, one final holdout test.

Ridge regression on all engineered features is the primary point model: in the 2011-2016 rolling
comparison it had the lowest error and no other model beat it reliably (see compare.py).
The boosted model stays as a comparison and supplies the shape of the 80% ranges.
"""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import TRADITIONAL, feature_columns

try:
    from xgboost import XGBRegressor
    BACKEND = "xgboost"
except ImportError:
    XGBRegressor = None
    BACKEND = "sklearn GradientBoostingRegressor (xgboost not installed)"

PRIMARY = "Ridge"
RIDGE_ALPHAS = [1, 10, 100, 300, 1000, 3000]

GRID = [dict(k=k, n_estimators=n, max_depth=d)
        for k in (10, 20, 30) for n in (150, 300) for d in (2, 3)]


def booster(n_estimators, max_depth, seed=42):
    common = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.03,
                  subsample=0.8, random_state=seed)
    if XGBRegressor is not None:
        return XGBRegressor(colsample_bytree=0.8, n_jobs=1, **common)
    return GradientBoostingRegressor(**common)


def career_weights(df):
    """Down-weight long careers so they do not dominate training."""
    n = df.groupby("playerID").playerID.transform("size")
    w = 1 / np.sqrt(n)
    return (w / w.mean()).to_numpy()


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def fit_boosted(train, params, cols):
    w = career_weights(train)
    selector = RFE(booster(50, 3), n_features_to_select=params["k"], step=5)
    selector.fit(train[cols], train.target_RC, sample_weight=w)
    chosen = [c for c, keep in zip(cols, selector.support_) if keep]
    m = booster(params["n_estimators"], params["max_depth"])
    m.fit(train[chosen], train.target_RC, sample_weight=w)
    return m, chosen


INTERVAL = (0.1, 0.9)  # 80% prediction interval


def fit_interval(train, params, chosen, alphas=INTERVAL):
    """Quantile gradient boosting for the lower and upper bounds, on the features RFE chose."""
    w = career_weights(train)
    models = []
    for a in alphas:
        m = GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=params["n_estimators"],
                                      max_depth=params["max_depth"], learning_rate=0.05,
                                      subsample=0.8, random_state=42)
        models.append(m.fit(train[chosen], train.target_RC, sample_weight=w))
    return models


def conformal_quantile(scores, tail):
    """Finite-sample conformal quantile: the ceil((n+1)(1-tail))-th smallest score."""
    s = np.sort(np.asarray(scores, float))
    k = int(np.ceil((len(s) + 1) * (1 - tail)))
    return float(s[min(k, len(s)) - 1])


def calibrate_interval(models, cal, chosen, alphas=INTERVAL):
    """Split conformalized quantile regression, one correction per side.

    On a calibration season the models never saw, measure how far actual results fall
    outside each bound, and return the shifts that make each tail hold its target share.
    A negative shift narrows that side; a positive one widens it.
    """
    lo, hi = (m.predict(cal[chosen]) for m in models)
    y = cal.target_RC.to_numpy()
    return conformal_quantile(lo - y, alphas[0]), conformal_quantile(y - hi, 1 - alphas[1])


def predict_interval(models, X, point, shift=(0.0, 0.0)):
    lo, hi = (m.predict(X) for m in models)
    lo, hi = lo - shift[0], hi + shift[1]
    lo = np.minimum(lo, point)  # quantile fits are separate models: keep lo <= point <= hi
    hi = np.maximum(hi, point)
    return lo, hi


def interval_report(y, lo, hi):
    y = np.asarray(y)
    return dict(coverage_pct=100 * float(((y >= lo) & (y <= hi)).mean()),
                below_pct=100 * float((y < lo).mean()), above_pct=100 * float((y > hi).mean()),
                mean_width=float(np.mean(hi - lo)))


def season_folds(train, n_folds=3):
    # Each validation season needs at least one earlier season to train on.
    for year in sorted(train.target_year.unique())[1:][-n_folds:]:
        yield train[train.target_year < year], train[train.target_year == year]


def ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def fit_ridge(train, cols, alphas=RIDGE_ALPHAS):
    """Choose alpha with season-ordered folds inside `train`, then refit on all of it."""
    scores = []
    for a in alphas:
        scores.append(np.mean([rmse(va.target_RC, ridge(a).fit(tr[cols], tr.target_RC).predict(va[cols]))
                               for tr, va in season_folds(train)]))
    alpha = alphas[int(np.argmin(scores))]
    return ridge(alpha).fit(train[cols], train.target_RC), alpha, float(min(scores))


def evaluate(panel, test_seasons=2, grid=GRID, return_model=False):
    cols = feature_columns()
    years = sorted(panel.target_year.unique())
    held = years[-test_seasons:]
    train = panel[panel.target_year < held[0]]
    test = panel[panel.target_year.isin(held)].copy()

    # Hyperparameters and feature count are chosen on training seasons only.
    scores = []
    for params in grid:
        fold = []
        for tr, va in season_folds(train):
            m, chosen = fit_boosted(tr, params, cols)
            fold.append(rmse(va.target_RC, m.predict(va[chosen])))
        scores.append(float(np.mean(fold)))
    best = grid[int(np.argmin(scores))]

    model, chosen = fit_boosted(train, best, cols)
    test["boosted_pred"] = model.predict(test[chosen])
    ridge_model, alpha, ridge_cv = fit_ridge(train, cols)
    test["pred"] = test["ridge_pred"] = ridge_model.predict(test[cols])
    results = {PRIMARY: rmse(test.target_RC, test.pred), "boosted + RFE": rmse(test.target_RC, test.boosted_pred)}
    for name, feats in (("linear, traditional stats", TRADITIONAL), ("linear, all features", cols)):
        lin = LinearRegression().fit(train[feats], train.target_RC)
        p = lin.predict(test[feats])
        results[name] = rmse(test.target_RC, p)
        test["traditional_pred" if feats is TRADITIONAL else "linear_all_pred"] = p
    results["repeat last season"] = rmse(test.target_RC, test.RC)
    results["Marcel"] = rmse(test.target_RC, test.marcel_RC)

    # 80% ranges: quantile boosting fit on all but the last training season, which is kept to
    # calibrate them (conformal); the range is then widened if needed to contain the Ridge
    # prediction. The test seasons are only scored, never used to adjust.
    cal_year = train.target_year.max()
    proper, cal = train[train.target_year < cal_year], train[train.target_year == cal_year]
    q_models = fit_interval(proper, best, chosen)
    shift = calibrate_interval(q_models, cal, chosen)
    raw_lo, raw_hi = predict_interval(q_models, test[chosen], test.pred)
    lo, hi = predict_interval(q_models, test[chosen], test.pred, shift)
    test["pred_lo"], test["pred_hi"] = lo, hi
    interval = dict(nominal_pct=100 * (INTERVAL[1] - INTERVAL[0]), method="conformalized quantile regression",
                    calibration_season=int(cal_year), calibration_rows=len(cal),
                    shift_lo=shift[0], shift_hi=shift[1], **interval_report(test.target_RC, lo, hi),
                    uncalibrated=interval_report(test.target_RC, raw_lo, raw_hi))

    gain = {k: 100 * (v - results[PRIMARY]) / v for k, v in results.items() if k != PRIMARY}
    report = dict(primary=PRIMARY, ridge_alpha=alpha, ridge_cv_rmse=ridge_cv, backend=BACKEND,
                  train_rows=len(train), test_rows=len(test), test_seasons=[int(y) for y in held],
                  best_params=best, cv_rmse=min(scores), test_rmse=results, rmse_reduction_pct=gain,
                  interval=interval, selected_features=chosen, primary_features=cols)
    if return_model:  # fitted models, for explanations
        return report, test, dict(ridge=ridge_model, ridge_features=cols, boosted=model,
                                  boosted_features=chosen, train=train,
                                  interval_models=q_models, interval_shift=shift)
    return report, test
