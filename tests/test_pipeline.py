"""Code checks on small FAKE data. Numbers produced here are not project results."""
import itertools

import numpy as np
import pandas as pd
import pytest

from moneyballml.data import COUNTS, POSITIONS, load
from moneyballml.fakedata import write_fake_lahman
from moneyballml.features import build_panel
from moneyballml.model import evaluate
from moneyballml.optimize import best_roster


def fake_files(path, n=120):
    write_fake_lahman(path, n)


def test_end_to_end(tmp_path):
    fake_files(tmp_path)
    panel = build_panel(load(tmp_path))
    report, test = evaluate(panel, grid=[dict(k=10, n_estimators=30, max_depth=2)])
    assert report["test_seasons"] == [2015, 2016]
    assert np.isfinite(list(report["test_rmse"].values())).all()
    assert "Marcel" in report["test_rmse"]
    assert (test.pred_lo <= test.pred + 1e-9).all() and (test.pred <= test.pred_hi + 1e-9).all()
    iv = report["interval"]
    assert 0 <= iv["coverage_pct"] <= 100 and iv["mean_width"] > 0
    assert abs(iv["coverage_pct"] + iv["below_pct"] + iv["above_pct"] - 100) < 1e-6
    roster = best_roster(test[test.target_year == 2016], 60_000_000)
    assert len(roster) == 8 and roster.target_salary.sum() <= 60_000_000


def test_export_bundle(tmp_path):
    import json
    from moneyballml.export import build
    fake_files(tmp_path)
    pd.DataFrame({"playerID": [f"p{i}" for i in range(120)], "birthYear": 1985,
                  "nameFirst": "Fake", "nameLast": [f"Player{i}" for i in range(120)]}) \
      .to_csv(tmp_path / "People.csv", index=False)
    report, test = evaluate(build_panel(load(tmp_path)), grid=[dict(k=10, n_estimators=30, max_depth=2)])
    (tmp_path / "metrics.json").write_text(json.dumps(report))
    test[["playerID", "POS", "yearID", "target_year", "age", "PA", "RC", "OPS", "pred",
          "traditional_pred", "marcel_RC", "pred_lo", "pred_hi", "target_salary", "target_RC"]] \
        .to_csv(tmp_path / "predictions.csv", index=False)
    out = build(tmp_path, tmp_path)
    assert len(out["players"]) == len(test) and out["players"][0]["name"].startswith("Fake")
    assert out["rosters"]
    for r in out["rosters"]:
        for k in ("expected", "balanced", "cautious", "marcel", "traditional"):
            assert r[k]["cost"] <= r["budget"] and len(r[k]["ids"]) == 8
        # Maximising the floor can only raise (or keep) the roster's total floor.
        assert r["cautious"]["lo"] >= r["expected"]["lo"] - 1e-6
        assert r["expected"]["pred"] >= r["cautious"]["pred"] - 1e-6
    json.dumps(out)  # must be serialisable


def test_no_future_leakage(tmp_path):
    fake_files(tmp_path, 20)
    raw = load(tmp_path)
    changed = raw.copy()
    changed.loc[changed.yearID > 2011, "H"] = 0
    keys = ["playerID", "yearID"]
    a, b = (build_panel(d).query("yearID <= 2011").set_index(keys) for d in (raw, changed))
    cols = [c for c in a.columns if not c.startswith("target")]
    common = a.index.intersection(b.index)
    pd.testing.assert_frame_equal(a.loc[common, cols], b.loc[common, cols])


def _season(pid, year, **counts):
    row = dict.fromkeys(COUNTS, 0)
    row.update(playerID=pid, yearID=year, POS="1B", birthYear=year + 1 - 29, **counts)
    return row


def test_marcel_hand_computed():
    from moneyballml.marcel import marcel
    # League: one average hitter per season. 600 PA = 500 AB + 100 BB; 150 H incl. 30 2B, 5 3B, 20 HR.
    avg = dict(AB=500, BB=100, H=150, HR=20, **{"2B": 30, "3B": 5})
    league = [_season("lg", y, **avg) for y in (2010, 2011, 2012)]

    # A league-average age-29 player with three full seasons: rates stay league rates,
    # projected PA = 0.5*600 + 0.1*600 + 200 = 560.
    alone = marcel(pd.DataFrame(league)).set_index(["playerID", "yearID"]).marcel_RC
    pa = 560
    h, bb, ab = 150 / 600 * pa, 100 / 600 * pa, 500 / 600 * pa
    tb = (150 + 30 + 2 * 5 + 3 * 20) / 600 * pa
    assert alone[("lg", 2012)] == pytest.approx((h + bb) * tb / (ab + bb))

    raw = pd.DataFrame(league + [_season("x", 2012, AB=100, BB=0, H=40, HR=10, **{"2B": 0, "3B": 0})])
    got = marcel(raw).set_index(["playerID", "yearID"]).marcel_RC

    # One hot 100-PA season (weight 5) is mostly regressed away by 1200 PA of league average.
    # League rates here are pooled over both players in 2012 (700 PA).
    lg = {"AB": 600 / 700, "H": 190 / 700, "2B": 30 / 700, "3B": 5 / 700, "HR": 30 / 700, "BB": 100 / 700}
    own = {"AB": 100, "H": 40, "2B": 0, "3B": 0, "HR": 10, "BB": 0}
    rate = {s: (5 * own[s] + 1200 * lg[s]) / (5 * 100 + 1200) for s in own}
    c = {s: r * (0.5 * 100 + 200) for s, r in rate.items()}
    tb = c["H"] + c["2B"] + 2 * c["3B"] + 3 * c["HR"]
    assert got[("x", 2012)] == pytest.approx((c["H"] + c["BB"]) * tb / (c["AB"] + c["BB"]))


def test_marcel_age_adjustment():
    from moneyballml.marcel import marcel
    avg = dict(AB=500, BB=100, H=150, HR=20, **{"2B": 30, "3B": 5})
    young = _season("y", 2012, **avg); young["birthYear"] = 2013 - 24
    old = _season("o", 2012, **avg); old["birthYear"] = 2013 - 36
    got = marcel(pd.DataFrame([young, old])).set_index("playerID").marcel_RC
    assert got["y"] > got["o"]


def test_conformal_quantile():
    from moneyballml.model import conformal_quantile
    s = np.arange(1, 10)  # n = 9: ceil(10 * 0.9) = 9th smallest
    assert conformal_quantile(s, 0.1) == 9
    assert conformal_quantile(s, 0.5) == 5  # ceil(10 * 0.5) = 5th smallest
    assert conformal_quantile(np.arange(1, 4), 0.1) == 3  # too few points: fall back to the max


def test_calibration_fixes_a_too_narrow_range():
    from moneyballml.model import calibrate_interval, interval_report, predict_interval

    class Const:  # a "model" that always predicts the same bound
        def __init__(self, v): self.v = v
        def predict(self, X): return np.full(len(X), self.v)

    rng = np.random.default_rng(1)
    y = lambda n: rng.normal(50, 10, n)
    cal = pd.DataFrame({"f": 0, "target_RC": y(2000)})
    models = [Const(45), Const(55)]  # far too narrow for sd 10
    shift = calibrate_interval(models, cal, ["f"])
    assert shift[0] > 0 and shift[1] > 0
    test_y = y(5000)
    X = pd.DataFrame({"f": np.zeros(5000)})
    lo, hi = predict_interval(models, X, np.full(5000, 50.0), shift)
    rep = interval_report(test_y, lo, hi)
    assert 77 < rep["coverage_pct"] < 83 and 8 < rep["below_pct"] < 12


def test_bootstrap_detects_a_clear_winner():
    from moneyballml.backtest import bootstrap_diff
    rng = np.random.default_rng(0)
    y = rng.normal(50, 20, 600)
    df = pd.DataFrame({"playerID": np.repeat([f"p{i}" for i in range(300)], 2), "target_RC": y,
                       "pred": y + rng.normal(0, 5, 600), "base": y + rng.normal(0, 15, 600)})
    r = bootstrap_diff(df, "base", n_boot=300)
    assert r["players"] == 300 and r["ci_low"] > 0 and r["share_model_better"] == 1.0
    same = bootstrap_diff(df.assign(base=df.pred), "base", n_boot=50)
    assert same["diff"] == 0 and same["ci_low"] == 0 == same["ci_high"]


def test_backtest_pieces_on_fake_data(tmp_path):
    from moneyballml.backtest import ablation, cold_start, coverage_groups, population, rolling_origin
    fake_files(tmp_path)
    raw = load(tmp_path)
    panel = build_panel(raw)
    seasons, pooled = rolling_origin(panel, years=[2015, 2016], grid=[dict(k=10, n_estimators=30, max_depth=2)])
    assert [s["season"] for s in seasons] == [2015, 2016]
    for s in seasons:  # every model is scored on exactly the same rows
        assert s["test_rows"] == (panel.target_year == s["season"]).sum()
    assert set(pooled.target_year) == {2015, 2016}
    cov = coverage_groups(pooled)
    assert sum(g["rows"] for g in cov["age"].values()) == len(pooled)
    assert sum(g["rows"] for g in cold_start(pooled).values()) == len(pooled)
    abl = ablation(panel, years=[2016], n_estimators=20, max_depth=2)
    assert [r["id"] for r in abl] == ["E1", "E2", "E3", "E4", "E5"]
    pop = population(raw)
    assert pop["eligible_seasons"] <= pop["batter_seasons"]


def test_shap_contributions_add_up(tmp_path):
    from moneyballml.explain import explain, explain_linear
    fake_files(tmp_path)
    report, test, m = evaluate(build_panel(load(tmp_path)), return_model=True,
                               grid=[dict(k=10, n_estimators=30, max_depth=2)])
    assert report["primary"] == "Ridge" and report["ridge_alpha"] in (1, 10, 100, 300, 1000, 3000)
    for (imp, rows, base), pred, n in (
        (explain_linear(m["ridge"], test[m["ridge_features"]], top=3), test.pred, len(m["ridge_features"])),
        (explain(m["boosted"], test[m["boosted_features"]], top=3), test.boosted_pred, len(m["boosted_features"])),
    ):
        assert len(imp) == n
        total = np.array([base + sum(c["shap"] for c in r["contributions"]) + r["other"] for r in rows])
        np.testing.assert_allclose(total, pred, atol=1e-6)


def test_linear_shap_matches_the_shap_package():
    import shap
    from moneyballml.explain import explain_linear
    from moneyballml.model import ridge
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 4)) * [1, 5, 10, 0.1] + [0, 3, -2, 1], columns=list("abcd"))
    y = X.a * 2 - X.b + rng.normal(size=200)
    pipe = ridge(10).fit(X, y)
    _, rows, base = explain_linear(pipe, X, top=4)
    ours = np.array([[next(c["shap"] for c in r["contributions"] if c["feature"] == f) for f in "abcd"] for r in rows])
    ex = shap.LinearExplainer((pipe[-1].coef_ / pipe[0].scale_, pipe[-1].intercept_ - (pipe[-1].coef_ / pipe[0].scale_) @ pipe[0].mean_),
                               shap.maskers.Independent(X, max_samples=len(X)))
    np.testing.assert_allclose(ours, ex.shap_values(X), atol=1e-8)


def test_aging_curve_recovers_a_known_pattern():
    from moneyballml.aging import curve
    # Every player gains 10 RC/600 per year until 27, then loses 5 per year.
    rows = [dict(age=a, delta=(10 if a < 27 else -5), w=1.0) for a in range(22, 35) for _ in range(30)]
    c = curve(pd.DataFrame(rows), ages=range(22, 35))
    assert c["peak_age"] == 27
    levels = {p["age"]: p["level"] for p in c["points"]}
    assert levels[27] - levels[22] == pytest.approx(50) and levels[30] - levels[27] == pytest.approx(-15)


def test_similar_players_use_only_earlier_seasons(tmp_path):
    from moneyballml.similar import similar_players
    fake_files(tmp_path, 40)
    panel = build_panel(load(tmp_path))
    queries = panel[panel.target_year == 2016]
    sims = similar_players(panel, queries, k=3)
    assert len(sims) == len(queries)
    for (pid, year), comps in sims.items():
        assert len(comps) == 3 and all(c["id"] != pid for c in comps)
        assert all(c["season"] + 1 < year for c in comps)  # outcome known before the query season


def test_replacement_level_by_rank():
    from moneyballml.value import replacement_levels
    rows = [dict(POS=p, pred=float(v)) for p, n in (("C", 60), ("1B", 60), ("2B", 60), ("3B", 60), ("SS", 60), ("OF", 180))
            for v in range(n, 0, -1)]
    lv = replacement_levels(pd.DataFrame(rows))
    # C: ranks 31-45 of 60..1 are values 30..16, mean 23. OF: ranks 91-135 of 180..1 are 90..46, mean 68.
    assert lv["C"] == pytest.approx(23) and lv["OF"] == pytest.approx(68)


def test_cvar_optimizer_matches_brute_force():
    from moneyballml.optimize import cvar_roster
    rng = np.random.default_rng(3)
    p = pd.DataFrame(dict(POS=["C"] * 4 + ["SS"] * 4, target_salary=[9, 6, 4, 1, 8, 5, 3, 1]))
    R = rng.normal(50, 1, (8, 40)) * np.array([1, 1.2, 0.8, 0.5, 1, 1.3, 0.9, 0.4])[:, None] \
        + rng.normal(0, 1, (8, 40)) * np.array([2, 25, 3, 1, 2, 30, 4, 1])[:, None]
    slots, alpha = {"C": 1, "SS": 1}, 0.2

    def score(i, j, w):
        tot = np.sort(R[i] + R[j])
        k = int(alpha * R.shape[1])
        return (1 - w) * tot.mean() + w * tot[:k].mean()
    for w in (0.0, 0.5, 1.0):
        got = cvar_roster(p, R, 11, alpha=alpha, weight=w, slots=slots).index.tolist()
        best = max(((i, j) for i in range(4) for j in range(4, 8) if p.target_salary[i] + p.target_salary[j] <= 11),
                   key=lambda ij: score(*ij, w))
        assert score(*got, w) == pytest.approx(score(*best, w))


def test_scenarios_match_the_calibrated_range():
    from moneyballml.strategies import simulate
    season = pd.DataFrame(dict(pred=[60.0], pred_lo=[40.0], pred_hi=[90.0]))
    s = simulate(season, n=200_000)[0]
    assert np.quantile(s, 0.1) == pytest.approx(40, abs=0.5)
    assert np.quantile(s, 0.9) == pytest.approx(90, abs=0.5)
    assert np.median(s) == pytest.approx(60, abs=0.5)


def test_model_comparison_runs_on_identical_rows(tmp_path):
    from moneyballml.backtest import rolling_origin
    from moneyballml.compare import CANDIDATES, COMPLEXITY, compare
    fake_files(tmp_path)
    panel = build_panel(load(tmp_path))
    _, preds = rolling_origin(panel, years=[2016], grid=[dict(k=10, n_estimators=30, max_depth=2)])
    out = compare(panel, preds, years=[2016])
    assert out["rows"] == len(preds)
    assert set(COMPLEXITY) <= set(out["pooled_rmse"]) and out["recommended"] in COMPLEXITY
    assert set(out["chosen_params"]) == set(CANDIDATES)
    assert out["labels"]["pred"] == "Ridge"


def test_season_wins_sign_test():
    from moneyballml.strategies import season_wins
    mk = lambda e, a: {"expected": {"mean_actual": e}, "alt": {"mean_actual": a}}
    summary = {str(y): mk(100, 100 + d) for y, d in zip(range(2011, 2017), [5, 3, 2, 4, 1, 6])}
    summary["all"] = mk(0, 0)
    w = season_wins(summary)["alt"]
    assert w["wins"] == 6 and w["mean_gap"] == pytest.approx(3.5)
    assert w["sign_test_p"] == pytest.approx(2 / 64)  # 6 of 6: two-sided p = 2 * (1/2)^6
    summary["2016"] = mk(100, 100)  # a tie counts as half a win
    assert season_wins(summary)["alt"]["wins"] == 5.5


def test_rolling_strategy_test_runs(tmp_path, monkeypatch):
    import json
    import moneyballml.strategies as st
    from moneyballml.backtest import rolling_origin
    fake_files(tmp_path)
    _, preds = rolling_origin(build_panel(load(tmp_path)), years=[2015, 2016], grid=[dict(k=10, n_estimators=30, max_depth=2)])
    preds.to_csv(tmp_path / "backtest_predictions.csv", index=False)
    monkeypatch.setattr(st, "ROLLING_BUDGETS", [40e6, 60e6])
    # CVaR has its own brute-force test; leaving it out keeps this one fast.
    monkeypatch.setattr(st, "ROLLING_STRATEGIES", {k: v for k, v in st.ROLLING_STRATEGIES.items() if v[0] == "column"})
    st.rolling_main(tmp_path, tmp_path)
    out = json.loads((tmp_path / "strategies_rolling.json").read_text())
    assert set(out["summary"]) == {"2015", "2016", "all"}
    assert "boosted" in out["summary"]["all"] and "boosted" in out["season_wins"]
    assert all(c["with_salary"] > 0 for c in out["salary_coverage"].values())


def test_browser_optimiser_matches_python(tmp_path):
    """app/optimizer.js (run in Node) must find rosters as good as the SciPy integer program."""
    import json
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js not installed")
    rng = np.random.default_rng(7)
    cases = []
    for season in range(4):
        n = 140
        df = pd.DataFrame(dict(
            id=[f"s{season}p{i}" for i in range(n)],
            pos=rng.choice(["C", "1B", "2B", "3B", "SS", "OF", "OF", "OF"], n),
            salary=rng.integers(507, 30000, n) * 1000.0,  # whole thousands: the JS answer is exact
            pred=np.round(rng.gamma(4, 15, n), 3)))
        for budget in (8e6, 25e6, 60e6, 120e6):
            try:
                want = best_roster(df.rename(columns={"pos": "POS", "salary": "target_salary"}), budget).pred.sum()
            except ValueError:
                want = None
            cases.append(dict(players=df.to_dict("records"), budget=budget, want=want))
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    opt = (Path(__file__).resolve().parents[1] / "app" / "optimizer.js").as_posix()
    script = f"""
const {{ optimise }} = require({json.dumps(opt)});
const cases = require({json.dumps((tmp_path / "cases.json").as_posix())});
console.log(JSON.stringify(cases.map(c => {{ const r = optimise(c.players, c.budget, p => p.pred);
  return r && {{ value: r.value, cost: r.cost, n: r.picks.length, pos: r.picks.map(p => p.pos).sort().join() }}; }})));
"""
    got = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    for c, g in zip(cases, got):
        if c["want"] is None:
            assert g is None
            continue
        assert g["n"] == 8 and g["cost"] <= c["budget"] and g["pos"] == "1B,2B,3B,C,OF,OF,OF,SS"
        assert g["value"] == pytest.approx(c["want"], abs=1e-6)


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import moneyballml.api as api
    from moneyballml.serving import save_bundle
    fake_files(tmp_path)
    raw = load(tmp_path)
    report, test, models = evaluate(build_panel(raw), return_model=True, grid=[dict(k=10, n_estimators=30, max_depth=2)])
    save_bundle(tmp_path / "model.joblib", report, models)
    test.to_csv(tmp_path / "predictions.csv", index=False)
    monkeypatch.setenv("MONEYBALL_RESULTS", str(tmp_path))
    api.predictor.cache_clear(); api.projections.cache_clear()
    yield TestClient(api.app), raw, test
    api.predictor.cache_clear(); api.projections.cache_clear()


def test_api_predict_matches_the_pipeline(api_client):
    client, raw, test = api_client
    assert client.get("/health").json()["model_loaded"] is True
    info = client.get("/model").json()
    from moneyballml.features import feature_columns
    assert info["model"] == "Ridge" and info["n_features"] == len(feature_columns())
    for row in test.sample(5, random_state=0).itertuples():
        hist = raw[(raw.playerID == row.playerID) & (raw.yearID <= row.yearID)]
        body = dict(birth_year=int(hist.birthYear.iloc[0]), position=row.POS,
                    seasons=[{k: int(v) for k, v in r.items() if k in ["yearID", *COUNTS]}
                             for r in hist.to_dict("records")])
        r = client.post("/predict", json=body)
        assert r.status_code == 200, r.text
        out = r.json()
        assert out["season"] == row.target_year
        assert out["projected_runs_created"] == pytest.approx(row.pred, abs=1e-6)
        assert out["range_80"] == pytest.approx([row.pred_lo, row.pred_hi], abs=1e-6)
        ex = out["explanation"]
        assert ex["base"] + sum(c["shap"] for c in ex["contributions"]) + ex["other"] == pytest.approx(row.pred, abs=1e-6)


def test_api_validation_and_lookups(api_client):
    client, raw, test = api_client
    bad = dict(birth_year=1990, position="SS", seasons=[dict(yearID=2015, G=100, AB=300, H=320)])
    assert client.post("/predict", json=bad).status_code == 422
    assert client.post("/predict", json=dict(bad, position="P")).status_code == 422
    few = client.post("/predict", json=dict(birth_year=1990, position="SS", seasons=[dict(yearID=2015, G=20, AB=40, H=10)])).json()
    assert any("plate appearances" in w for w in few["warnings"])
    top = client.get("/projections", params=dict(season=2016, position="OF", limit=3)).json()
    assert len(top) == 3 and all(p["position"] == "OF" and p["season"] == 2016 for p in top)
    assert top[0]["projected_runs_created"] >= top[-1]["projected_runs_created"]
    assert client.get("/players/nobody").status_code == 404
    pid = test.playerID.iloc[0]
    assert client.get(f"/players/{pid}").json()[0]["player_id"] == pid
    ro = client.post("/roster", json=dict(season=2016, budget=60e6)).json()
    assert len(ro["players"]) == 8 and ro["cost"] <= 60e6
    assert client.post("/roster", json=dict(season=1990, budget=60e6)).status_code == 404


def test_tracking_flattens_and_sanitises_keys():
    from moneyballml.tracking import flatten
    f = flatten({"test_rmse": {"boosted + RFE": 24.1, "Ridge": 23.9}, "grid": [1, 2], "a": {"b": {"c": 1}}})
    assert f == {"test_rmse.boosted _ RFE": 24.1, "test_rmse.Ridge": 23.9, "grid": [1, 2], "a.b.c": 1}


def test_mlflow_run_is_recorded(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from moneyballml.tracking import log_run
    art = tmp_path / "metrics.json"
    art.write_text("{}")
    uri = "sqlite:///" + (tmp_path / "t.db").as_posix()
    run_id = log_run("test", params={"ridge_alpha": 100, "boosted": {"k": 30}},
                     metrics={"test_rmse": {"Ridge": 23.9}, "label": "x", "ok": True}, artifacts=[art], uri=uri)
    run = mlflow.tracking.MlflowClient(uri).get_run(run_id)
    assert run.data.params == {"ridge_alpha": "100", "boosted.k": "30"}
    assert run.data.metrics == {"test_rmse.Ridge": 23.9}  # text and booleans are not metrics
    assert run.data.tags["stage"] == "test"


def test_wilson_interval():
    from moneyballml.analysis import wilson
    lo, hi = wilson(80, 100)
    assert lo == pytest.approx(71.1, abs=0.1) and hi == pytest.approx(86.7, abs=0.1)  # standard Wilson 95% values
    lo, hi = wilson(1915, 2393)
    assert lo < 80 < hi


def test_prior_salary_falls_back_to_league_minimum():
    from moneyballml.analysis import add_prior_salary
    rolling = pd.DataFrame(dict(playerID=["a", "b"], target_year=[2016, 2016]))
    sal = pd.DataFrame(dict(playerID=["a", "c", "a"], yearID=[2015, 2015, 2015], salary=[1_000_000, 500_000, 250_000]))
    out = add_prior_salary(rolling, sal)
    assert out.prior_salary.tolist() == [1_250_000, 250_000]  # a: both stints summed; b: 2015 league minimum
    assert out.prior_known.tolist() == [True, False]


def test_analysis_pieces_on_fake_data(tmp_path):
    from moneyballml.analysis import coverage_with_ci, oracle_share, prospective_rosters, sensitivity
    from moneyballml.backtest import rolling_origin
    fake_files(tmp_path)
    panel = build_panel(load(tmp_path))
    _, rolling = rolling_origin(panel, years=[2016], grid=[dict(k=10, n_estimators=30, max_depth=2)])
    rolling["prior_salary"] = rolling.target_salary
    budgets = [40e6, 60e6]
    share = oracle_share(rolling, budgets)
    assert all(0 < v <= 100 + 1e-9 for k, v in share["all"].items() if "Oracle" not in k)  # nobody beats hindsight
    pro = prospective_rosters(rolling, budgets)
    assert all(r["mean_overlap"] == 8 for r in pro["summary"])  # same prices -> same rosters
    sens = sensitivity(rolling, budgets=(40e6,), draws=5)
    assert {r["scenario"] for r in sens["summary"]} >= {"cap 10% lower", "projections +/-5% noise"}
    cov = coverage_with_ci(rolling)
    assert cov[0]["group"] == "All players" and cov[0]["n"] == len(rolling)


def _salary_inputs(tmp_path, n=120):
    fake_files(tmp_path, n)
    people = pd.DataFrame({"playerID": [f"p{i}" for i in range(n)], "debut": [f"{2003 + i % 8}-04-01" for i in range(n)]})
    return build_panel(load(tmp_path)), people, pd.read_csv(tmp_path / "Salaries.csv")


def test_salary_frame_features(tmp_path):
    from moneyballml.salary import salary_frame
    panel, people, sal = _salary_inputs(tmp_path)
    f = salary_frame(panel, people, sal)
    row = f.iloc[0]
    assert row.service == row.yearID - (2003 + int(row.playerID[1:]) % 8) + 1
    assert row.min_next == sal[sal.yearID == row.target_year].salary.min()
    s = sal.set_index(["playerID", "yearID"]).salary
    assert row.salary_t == s.get((row.playerID, row.yearID)) and row.target_salary == s.get((row.playerID, row.target_year))


def test_salary_forecast_uses_only_earlier_seasons(tmp_path):
    from moneyballml.salary import forecast, salary_frame
    panel, people, sal = _salary_inputs(tmp_path)
    f = salary_frame(panel, people, sal)
    a = forecast(f, [2014]).set_index("playerID").salary_forecast
    changed = f.copy()
    changed.loc[changed.target_year >= 2014, "target_salary"] *= 3  # outcomes of the test season and later
    b = forecast(changed, [2014]).set_index("playerID").salary_forecast
    pd.testing.assert_series_equal(a, b)


def test_salary_forecast_learns_no_change(tmp_path):
    from moneyballml.salary import forecast, salary_frame
    panel, people, sal = _salary_inputs(tmp_path)
    f = salary_frame(panel, people, sal)
    f["target_salary"] = f.salary_t  # every contract stays the same
    fc = forecast(f[f.salary_t.notna()], [2015, 2016])
    assert np.allclose(fc.salary_forecast, fc.salary_t, rtol=0.02)


def test_playground_export_reproduces_projections(tmp_path):
    """The dashboard playground recomputes Ridge projections in the browser from exported coefficients
    and stat lines; that formula must give back the pipeline's projections."""
    from moneyballml.export import _playground
    from moneyballml.features import add_metrics
    from moneyballml.serving import save_bundle
    fake_files(tmp_path)
    report, test, models = evaluate(build_panel(load(tmp_path)), return_model=True, grid=[dict(k=10, n_estimators=30, max_depth=2)])
    save_bundle(tmp_path / "model.joblib", report, models)
    pg = _playground(tmp_path, tmp_path, test)
    assert len(pg["players"]) == len(test)
    for r in test.itertuples():
        e = pg["players"][f"{r.playerID}|{r.target_year}"]
        y = pg["intercept"] + sum(c * (x - m) / s for c, x, m, s in zip(pg["coef"], e["x"], pg["mean"], pg["scale"]))
        assert y == pytest.approx(r.pred, abs=1e-3)
        # The exported raw stat line rebuilds the season's rate features (what the browser recomputes on edit).
        m = add_metrics(pd.DataFrame([e["raw"]])).iloc[0]
        for f in ("OBP", "SLG", "RC", "RC_per_PA", "BB_rate"):
            assert m[f] == pytest.approx(e["x"][pg["features"].index(f)], abs=1e-5)
        assert 1 <= e["k"] <= 3


def test_optimizer_matches_brute_force():
    p = pd.DataFrame(dict(POS=["C"] * 4 + ["SS"] * 4, pred=[9, 7, 5, 2, 8, 6, 4, 1],
                          target_salary=[9, 6, 4, 1, 8, 5, 3, 1]))
    got = best_roster(p, 11, slots={"C": 1, "SS": 1}).pred.sum()
    want = max(p.pred[i] + p.pred[j] for i, j in itertools.product(range(4), range(4, 8))
               if p.target_salary[i] + p.target_salary[j] <= 11)
    assert got == want
