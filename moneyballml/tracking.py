"""Optional MLflow experiment tracking.

Add --mlflow to `moneyballml.run`, `moneyballml.backtest` or `moneyballml.compare` to record the run's
settings, metrics and output files. Runs are stored locally in mlflow.db and mlruns/ (set
MLFLOW_TRACKING_URI to use a server). Browse them with:

    mlflow ui --backend-store-uri sqlite:///mlflow.db

Requires `pip install -r requirements-tracking.txt`. Without --mlflow, MLflow is never imported.
"""
import os
import re

DEFAULT_URI = "sqlite:///mlflow.db"
EXPERIMENT = "MoneyballML"


def _key(k):
    # MLflow keys allow letters, digits, _ - . / and spaces.
    return re.sub(r"[^0-9A-Za-z_\-./ ]", "_", str(k)).strip()


def flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        name = f"{prefix}{_key(k)}"
        if isinstance(v, dict):
            out.update(flatten(v, name + "."))
        else:
            out[name] = v
    return out


def log_run(name, params=None, metrics=None, artifacts=(), tags=None, uri=None):
    """Record one run. Numeric metrics only; params are stored as text. Returns the MLflow run id."""
    import mlflow
    mlflow.set_tracking_uri(uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"stage": name, **(tags or {})})
        p = {k: str(v)[:500] for k, v in flatten(params).items()}
        if p:
            mlflow.log_params(p)
        m = {k: float(v) for k, v in flatten(metrics).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if m:
            mlflow.log_metrics(m)
        for path in artifacts:
            if os.path.exists(path):
                mlflow.log_artifact(str(path))
        return run.info.run_id
