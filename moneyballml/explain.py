"""SHAP explanations of model predictions.

Every number here comes from the fitted model: for each player, the base value plus the
feature contributions adds up to the model's prediction (checked; a mismatch stops the run).

- Ridge (the primary model): exact linear SHAP values. With standardised inputs the model is
  pred = intercept + sum_j w_j * (x_j - mean_j) / sd_j, so feature j contributes
  w_j * (x_j - mean_j) / sd_j and the base value is the intercept: the prediction for a player
  at the training average. This equals shap.LinearExplainer with the training data as background,
  treating features as independent.
- Tree models: shap.TreeExplainer (exact TreeSHAP).
"""
import numpy as np
import pandas as pd


def _package(sv, base, X, pred, top):
    gap = np.abs(base + sv.sum(axis=1) - pred).max()
    if gap > 1e-6:
        raise RuntimeError(f"SHAP values do not add up to the predictions (max gap {gap})")
    imp = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values(ascending=False)
    importance = [dict(feature=f, mean_abs=float(v)) for f, v in imp.items()]
    rows = []
    for i in range(len(X)):
        order = np.argsort(-np.abs(sv[i]))
        shown = order[:top]
        rows.append(dict(
            contributions=[dict(feature=X.columns[j], value=float(X.iat[i, j]), shap=float(sv[i, j])) for j in shown],
            other=float(sv[i, order[top:]].sum()),
        ))
    return importance, rows, float(base)


def explain_linear(pipeline, X, top=6):
    """Exact SHAP values for a StandardScaler + linear model pipeline."""
    scaler, lin = pipeline[0], pipeline[-1]
    sv = (X.to_numpy(float) - scaler.mean_) / scaler.scale_ * lin.coef_
    return _package(sv, lin.intercept_, X, pipeline.predict(X), top)


def explain(model, X, top=6):
    """TreeSHAP values for a tree ensemble. Returns (global importance, per-row explanations, base)."""
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    base = float(np.ravel(explainer.expected_value)[0])
    return _package(sv, base, X, model.predict(X), top)
