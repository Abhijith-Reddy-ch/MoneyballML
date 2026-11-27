"""Train a stand-in model on FAKE data, for building and smoke-testing the Docker image in CI.

python -m moneyballml.demo_model --out results

Writes results/model.joblib and results/predictions.csv in the same format as moneyballml.run.
The numbers mean nothing: for real projections, run moneyballml.run on the Lahman data.
"""
import argparse
import tempfile
from pathlib import Path

from .data import load
from .fakedata import write_fake_lahman
from .features import build_panel
from .model import evaluate
from .serving import save_bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        write_fake_lahman(tmp)
        report, test, models = evaluate(build_panel(load(tmp)), return_model=True,
                                        grid=[dict(k=10, n_estimators=30, max_depth=2)])
    save_bundle(out / "model.joblib", report, models)
    test.to_csv(out / "predictions.csv", index=False)
    print(f"Wrote a stand-in model trained on fake data to {out}/ (not real projections)")


if __name__ == "__main__":
    main()
