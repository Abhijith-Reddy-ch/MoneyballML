# MoneyballML

Player valuation and roster optimisation on MLB data, 2007-2016.

## Results (real data)
Run on Lahman 2025, seasons 2007-2016. Position players with at least 100 plate appearances.
Library versions: pandas 3.1.1, scikit-learn 1.9.0, SciPy 1.18.1, NumPy 2.5.2, shap 0.54.1.
Training rows: 2777. Test rows: 794 (target seasons 2015 and 2016).

**Primary model: Ridge regression on all 55 engineered features** (standardised; alpha 100, chosen with
season-ordered folds inside the training seasons). It replaced gradient boosting after the 2011-2016
comparison below showed Ridge had the lowest error and no more complex model beat it reliably.
Gradient boosting (scikit-learn GradientBoostingRegressor with RFE; tuning kept 30 features, 300 trees,
depth 3) is still fitted: it supplies the shape of the 80% ranges and is reported for comparison.

| Model | Test RMSE (Runs Created) | Ridge's error reduction against it |
|---|---|---|
| **Ridge (primary)** | **23.89** | - |
| linear regression, all features | 23.84 | -0.2% |
| gradient boosting + RFE | 24.14 | +1.1% |
| Marcel (standard public projection) | 25.35 | +5.8% |
| linear, traditional stats | 25.49 | +6.3% |
| repeat last season | 26.24 | +9.0% |

On these two held-out seasons Ridge beats Marcel by 5.8% and traditional stats by 6.3%. Plain linear
regression is 0.05 better here, but over six seasons Ridge is reliably better (see the backtest), which is
why the choice rests on the backtest rather than on one holdout.

2016 roster backtest, $40M cap, 8 position players: cost $38.69M, predicted 728 Runs Created, actual 868.

### Prediction ranges
Each prediction comes with an 80% range (10th to 90th percentile). Quantile gradient boosting
gives the raw range, widened where needed to contain the Ridge prediction; it is then calibrated by conformalized quantile regression on the 2014 season,
which the quantile models never saw. The test seasons are never used to adjust it.

| | Inside range | Below | Above | Mean width (RC) |
|---|---|---|---|---|
| target | 80% | 10% | 10% | - |
| before calibration | 74.7% | 9.6% | 15.7% | 55.9 |
| after calibration | 78.0% | 7.9% | 14.1% | 59.7 |

Calibration moved coverage closer to 80% but not all the way: 2015-16 outcomes were more spread
out than 2014's, and the ceiling is still too low.

### Risk-aware rosters
`python -m moneyballml.strategies` (about 15 minutes, after `run`) backtests seven ways of picking the
roster on both held-out seasons, 2015 and 2016, at every budget from $5M to $100M in $2.5M steps
(78 season-budget cases). Each is scored on what its players actually produced.

- **expected**: maximise predicted runs.
- **balanced**: maximise the midpoint of the prediction and its 10th-percentile floor.
- **protect the floor**: maximise the floor.
- **CVaR**: maximise the average of the worst 20% of 300 simulated team seasons (conditional value at
  risk, solved exactly as an integer program). Each player's season is drawn from a split normal fitted to
  his calibrated range; players are drawn independently, which understates shared risk.
- **mean + CVaR**: half expected runs, half CVaR.
- **Marcel** and **traditional stats**: maximise those projections.

| Players picked by | Mean actual RC | Worst case | Spots below their floor | Beats "expected" at |
|---|---|---|---|---|
| Marcel | 748.5 | 467.4 | 27 of 624 | 54 of 78 |
| balanced | 747.0 | 392.2 | 45 of 624 | 41 of 78 |
| CVaR | 746.9 | 429.6 | 42 of 624 | 36 of 78 |
| protect the floor | 741.7 | 467.9 | 29 of 624 | 47 of 78 |
| mean + CVaR | 741.5 | 447.9 | 47 of 624 | 34 of 78 |
| expected (Ridge) | 725.6 | 429.9 | 63 of 624 | - |
| traditional stats | 677.1 | 367.7 | 72 of 624 | 21 of 78 |

With Ridge as the primary model, plain expected-value picks did worst of the model-based strategies
(725.6 on average), and every risk-aware strategy beat them. With boosting predictions the same test had
put expected-value picks on top (755.3). So a lower prediction error did not give better rosters. The likely
reason is that Ridge shrinks its predictions for the best hitters: its top 10% of predictions were 10.2 Runs
Created too low on average, against 6.4 for boosting, so it undervalues stars relative to mid-priced players.
Marcel's picks were the most consistent (748.5 on average, best or close to best in both versions).

Two seasons and 39 overlapping budgets each are not enough to rank these strategies reliably, and picking a
strategy from these results would be tuning on the test seasons. The six-season test below settles it.

### Roster strategies over six seasons
`python -m moneyballml.strategies --rolling` (about 30 minutes, after the backtest) repeats the strategy test on
every rolling season, 2011-2016, using predictions and ranges from models trained only on earlier seasons,
at every budget from $5M to $100M in $5M steps: 120 season-budget cases. It adds one more strategy, expected
runs from the boosted model, to compare Ridge and boosting directly as pickers. Salaries come from Lahman's
`Salaries.csv`; 2,159 of 2,393 hitters (90%) have one, and the rest cannot be picked.
Output: `results/strategies_rolling.json`.

Budgets within a season share players, so whole seasons are the honest unit. The sign test asks whether a
strategy beat Ridge's expected-runs picks in more seasons than chance would give; with six seasons only a
6-0 record reaches p < 0.05.

| Players picked by | Mean actual RC | Worst case | Spots below floor | Seasons beating Ridge picks | Mean gap | Sign-test p |
|---|---|---|---|---|---|---|
| Marcel | 736.9 | 467.4 | 67 of 960 | 4 of 6 | +15.1 | 0.69 |
| expected runs (boosting) | 734.3 | 446.3 | 44 of 960 | 4 of 6 | +12.5 | 0.69 |
| balanced | 731.4 | 392.2 | 59 of 960 | 4 of 6 | +9.6 | 0.69 |
| mean + CVaR | 729.4 | 447.9 | 63 of 960 | 4 of 6 | +7.6 | 0.69 |
| CVaR | 724.3 | 429.6 | 66 of 960 | 4 of 6 | +2.5 | 0.69 |
| expected runs (Ridge) | 721.8 | 429.9 | 73 of 960 | - | - | - |
| protect the floor | 713.8 | 378.4 | 55 of 960 | 3 of 6 | -8.0 | 1.00 |
| traditional stats | 697.1 | 367.7 | 77 of 960 | 1 of 6 | -24.7 | 0.22 |

Gap to Ridge's expected-runs picks, by season (mean actual Runs Created over that season's budgets):

| Season | Marcel | expected runs (boosting) | balanced | mean + CVaR | CVaR | protect the floor | traditional stats |
|---|---|---|---|---|---|---|---|
| 2011 | -3.0 | +26.7 | +7.2 | +10.3 | +6.8 | -1.1 | +24.0 |
| 2012 | +57.6 | +33.3 | +6.6 | +25.7 | +23.6 | -0.3 | -14.3 |
| 2013 | -35.9 | -35.2 | -18.2 | -18.3 | -50.2 | -115.1 | -30.6 |
| 2014 | +33.9 | -0.6 | +32.8 | +3.6 | -4.3 | +5.8 | -12.4 |
| 2015 | +5.8 | +29.7 | +29.8 | +25.8 | +15.9 | +51.8 | -82.3 |
| 2016 | +32.3 | +21.1 | -0.4 | -1.3 | +23.1 | +11.1 | -32.6 |

No strategy is reliably better than any other. Every model-based strategy beat Ridge's expected-runs picks in
4 of 6 seasons at best (p = 0.69), and the season-to-season swings (up to 115 Runs Created) are far larger than the
differences between strategies. Two things do hold up across all three versions of this test: picking by
traditional stats is worst (it beat Ridge's picks in 1 season of 6, by -24.7 on average), and Marcel's picks are
consistently competitive. Ridge's picks trail boosting's slightly (by 12.5 on average, 4 seasons of 6) despite
Ridge's better prediction error, consistent with Ridge undervaluing the best hitters; boosting's rosters also
had the fewest players fall below their floor (44 of 960).

The broader lesson: better player-level predictions (Ridge is 8% more accurate than Marcel) do not reliably
turn into better 8-man rosters, because roster outcomes are dominated by a few large surprises (injuries,
breakouts) that no model here predicts.

Full outputs are in `results/`.

## Backtesting, 2011-2016
`python -m moneyballml.backtest` (about 20 minutes) checks whether the holdout result holds across
seasons. Each test season is predicted by models trained and tuned only on earlier seasons
(rolling origin; a 4-setting tuning grid instead of 12 to keep six tuning runs affordable).
2,393 player-seasons in total. Output: `results/backtest.json`.

| Test season | Ridge | Boosting + RFE | Linear, all features | Marcel | Linear, traditional | Repeat last season | 80% range coverage |
|---|---|---|---|---|---|---|---|
| 2011 | 23.09 | 23.97 | 23.56 | 25.44 | 24.22 | 26.17 | 79.4% |
| 2012 | 23.75 | 24.49 | 24.13 | 25.85 | 25.94 | 27.91 | 78.9% |
| 2013 | 22.79 | 22.73 | 23.06 | 24.56 | 23.85 | 25.76 | 81.0% |
| 2014 | 21.36 | 21.18 | 21.47 | 24.11 | 23.01 | 24.86 | 81.8% |
| 2015 | 22.95 | 23.41 | 22.95 | 25.33 | 25.13 | 26.49 | 78.8% |
| 2016 | 24.59 | 24.90 | 24.48 | 25.37 | 25.80 | 25.99 | 80.2% |
| **all** | **23.10** | **23.47** | **23.29** | **25.11** | **24.68** | **26.21** | **80.0%** |

Ridge beat Marcel in all six seasons. Boosting was slightly better than Ridge in 2013 and 2014 only.

**Is the edge real?** Paired bootstrap, 2,000 resamples of players (not rows, since one player
appears in several seasons), 95% intervals for RMSE(other) - RMSE(Ridge):

| Compared with | RMSE gap | 95% interval | Verdict |
|---|---|---|---|
| repeat last season | +3.11 (11.8%) | +2.57 to +3.63 | Ridge better |
| Marcel | +2.01 (8.0%) | +1.58 to +2.49 | Ridge better |
| linear, traditional stats | +1.57 (6.4%) | +1.21 to +1.94 | Ridge better |
| boosted + RFE | +0.36 (1.6%) | +0.10 to +0.64 | Ridge better |
| linear, all features | +0.18 (0.8%) | +0.05 to +0.31 | Ridge better |

Ridge's edge over every other model is robust: all six intervals exclude zero, including the 8.0% gain
over Marcel.

**Which model to trust?** `python -m moneyballml.compare` (after the backtest) adds Ridge, Elastic Net,
Random Forest and two fixed equal-weight ensembles, all on the same 2,393 player-seasons. Ridge's and
Elastic Net's regularisation and the forest's leaf size are tuned per season with season-ordered folds
inside the training seasons (Ridge chose alpha 100 in five seasons and 300 in one, inside its grid).
Output: `results/models.json`.

| Model | RMSE 2011-16 | Worse than Ridge by (95% interval) |
|---|---|---|
| **Ridge** | **23.10** | best |
| Ensemble: linear + boosting | 23.13 | -0.11 to +0.18 (can't tell apart) |
| Ensemble: linear + forest + boosting | 23.14 | -0.13 to +0.20 (can't tell apart) |
| Elastic Net | 23.18 | +0.01 to +0.14 |
| Linear regression | 23.29 | +0.05 to +0.31 |
| Gradient boosting + RFE | 23.47 | +0.10 to +0.64 |
| Random Forest | 23.53 | +0.14 to +0.70 |
| Marcel (baseline) | 25.11 | |

Ridge is the simplest model that no other model reliably beats, and it has the lowest error, so it is the
primary model everywhere: predictions, explanations, value above replacement, rosters and the dashboard.
Boosting and forests do not add accuracy on this problem.

**Which features matter?** Feature ablation on the same rolling seasons. No feature selection or
tuning, so only the features change. Every set except E1 includes plate appearances.

| Set | Features | Count | Linear RMSE | Boosted RMSE |
|---|---|---|---|---|
| E1 | Traditional statistics | 5 | 24.68 | 25.01 |
| E2 | Efficiency statistics | 11 | 24.45 | 24.86 |
| E3 | Efficiency + age | 12 | 23.91 | 24.36 |
| E4 | Efficiency + age + history | 34 | 23.53 | 23.67 |
| E5 | All engineered features | 55 | 23.29 | 23.34 |

Each group helps. Age (E2 to E3) and multi-season history (E3 to E4) give the largest gains.

**Are the 80% ranges honest?** Pooled over all six seasons they hold 80.0% of outcomes
(9.2% below, 10.7% above), and every season is between 78.8% and 81.8%. They are least reliable for
young players (75.5% for 25 and under: too many beat their ceiling), hitters with one season of
history (73.2%) and part-timers with 100-299 PA (77.1%, with 12.0% below the floor).
They are a little too wide for 30-33 year olds (84.3%).

**Who the model covers.** Position players with 100+ PA in season t who played again in t+1.
Of 3,993 eligible player-seasons, 422 (10.6%) had no next season and cannot be scored, so the results
describe players who stayed in the majors (survivorship bias). Hitters with only one season of
history (counted from 2007, where the data starts) are harder to predict: Ridge RMSE 25.06 against
22.89 for three or more seasons. The model still beats Marcel for them (26.39), so no
separate cold-start model was added.

## Explanations and player insights
Produced by `python -m moneyballml.run` into `results/insights.json`, shown in the dashboard's
Players (click a player) and Insights tabs.

**SHAP explanations.** Exact SHAP values for the Ridge model. With standardised inputs Ridge is
`intercept + sum of w_j * (x_j - mean_j) / sd_j`, so each feature's contribution is its term in that sum and
the base value (46.9 RC) is the prediction for a player at the training average. A test checks these
match `shap.LinearExplainer` to within 1e-8, and the pipeline stops if any player's contributions do not add up
to his prediction. Most influential features, as mean absolute SHAP value over the 794 test hitters:
age (4.7), plate appearances (3.2), 3-season average Runs Created (3.1), last season's Runs Created (2.6), Runs Created two seasons ago (2.5).
Because many features are correlated (this season's, last season's and 3-season Runs Created), Ridge
spreads credit across them, so individual contributions can partly offset each other. TreeSHAP importances
for the boosted model are also saved, for comparison.

**Aging curves** (`aging.py`). Delta method: the average change in Runs Created per 600 PA between
back-to-back seasons (100+ PA each), weighted by the harmonic mean of the two seasons' PA, chained by age;
all hitters and by position group (catchers, infielders, outfielders), 3,130 season pairs. In this data hitters
barely improve after their early 20s and decline steadily from about 27: about 13 RC per 600 PA below their
highest point by 30 and 29 by 35. The delta method biases every step downward (players qualify after good
seasons and then regress), so the early "peak" (21 for all hitters, 25 for catchers) should not be read as a
true peak age. Age itself is validated out of time by the ablation: adding it cut linear RMSE from 24.45 to 23.91.

**Similar players** (`similar.py`). The 5 nearest earlier player-seasons on standardised age, OBP, ISO, walk
and strikeout rates, BABIP, Runs Created per PA and its change from the previous season. Only seasons
whose next season was already known are eligible, and never the player himself. This is descriptive:
a forecast built only from comparable players' next-season changes has RMSE 30.08 on the test hitters,
against 23.89 for Ridge.

**Value above replacement** (`value.py`). Replacement level at each position is the average predicted Runs
Created of the players ranked just below the league's starters (30 teams: ranks 31-45 at C, 1B, 2B, 3B, SS;
91-135 in the outfield), from predictions only. 2016 levels: C 26.7, 1B 37.1, 2B 28.0, 3B 25.8, SS 27.8, OF 29.2.
Each player gets predicted RC above replacement, the same for his floor, and above-replacement RC per $1M.

## Data
Download the Lahman Baseball Database (comma-delimited version) from SABR:
https://sabr.org/lahman-database/
Copy `Batting.csv`, `People.csv`, `Salaries.csv` and `Fielding.csv` into `data/`.

## Run
    pip install -r requirements.txt   # exact versions behind the numbers above (Python 3.12)
    python -m pytest -q
    python -m moneyballml.run --data data --budget 40000000      # model, ranges, SHAP, insights (~8 min)
    python -m moneyballml.backtest --data data                    # rolling 2011-2016 backtest (~20 min)
    python -m moneyballml.compare --data data                     # model comparison (~10 min, after backtest)
    python -m moneyballml.strategies                              # roster strategy backtest (~15 min, after run)
    python -m moneyballml.strategies --rolling                    # same on all six seasons (~30 min, after backtest)
    python -m moneyballml.export                                  # dashboard data

Outputs in `results/`: `metrics.json`, `predictions.csv`, `model.joblib`, `insights.json`, `backtest.json`,
`models.json`, `strategies.json`, `strategies_rolling.json`, `undervalued.csv`, `roster.csv`. The export refuses
a `strategies.json` built from older predictions.

## Prediction service (FastAPI)
`python -m moneyballml.run` also saves the trained models to `results/model.joblib`. Serve them with:

    uvicorn moneyballml.api:app --port 8000

Interactive documentation is at http://localhost:8000/docs.

| Endpoint | What it does |
|---|---|
| `GET /health` | service status and whether a model is loaded |
| `GET /model` | model, Ridge alpha, training seasons, test error, range coverage, library versions |
| `POST /predict` | next-season projection from a player's batting lines: Ridge prediction, calibrated 80% range, SHAP contributions, warnings |
| `GET /projections?season=&position=&limit=` | held-out projections, best first |
| `GET /players/{player_id}` | one player's held-out projections |
| `POST /roster` | best roster for a season and budget (`expected` or `floor` strategy) |

Example:

    curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"birth_year": 1991, "position": "OF",
      "seasons": [{"yearID": 2015, "G": 159, "AB": 575, "H": 172, "2B": 32, "3B": 6, "HR": 41, "BB": 92, "SO": 158,
                   "HBP": 10, "SF": 5, "SB": 11, "CS": 7}]}'

`/predict` builds features with the same code as training (`features.player_features`), so the service and the
pipeline agree: a test sends held-out players' raw batting lines through the API and checks the projection,
range and explanation match the pipeline's to within 1e-6. Training counted seasons from 2007; for the closest
match, send every season since then. Inputs are validated (for example, hits cannot exceed at-bats), and the
response warns when the last season has fewer than 100 plate appearances, the population the model was trained on.

## Docker
The image serves the trained model; it does not contain the Lahman data.

    python -m moneyballml.run --data data      # creates results/model.joblib and results/predictions.csv
    docker build -t moneyballml .
    docker run --rm -p 8000:8000 moneyballml

It installs only the run-time libraries (`requirements-api.txt`), at the versions the model was trained with,
and runs as a non-root user with a health check. Verified with Docker 29.6.2: the image (674 MB) builds,
Docker's health check reports healthy, and `/predict` inside the container returns the same 2016 projection for
Mike Trout as the pipeline (114.1922 Runs Created).

On Windows, Docker Desktop needs WSL 2 (`wsl --install` in an administrator terminal, then restart). If Docker
Desktop fails to start with "remove ...\Docker\run\dockerInference: The file cannot be accessed by the system"
(or the same error for `docker-secrets-engine\engine.sock`), a stale socket file was left behind by a forced
shutdown: quit Docker Desktop, rename `%LOCALAPPDATA%\Docker\run` (for example to `run.old`) and start it again.

## Experiment tracking (MLflow)
Add `--mlflow` to `moneyballml.run`, `moneyballml.backtest` or `moneyballml.compare` to record the run's settings,
metrics and output files (the model bundle, `metrics.json`, `backtest.json`, `models.json`):

    pip install -r requirements-tracking.txt
    python -m moneyballml.run --data data --mlflow
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Runs are stored locally in `mlflow.db` and `mlruns/`; set `MLFLOW_TRACKING_URI` to use a tracking server.
MLflow is optional and only imported when `--mlflow` is given.

## Continuous integration
`.github/workflows/ci.yml` runs on every push and pull request: the full test suite (fake data generated on the
fly, since the Lahman files are not in the repository; Node.js for the browser optimiser's test), and a Docker
build with a health-check smoke test, using a stand-in model trained on fake data (`python -m moneyballml.demo_model`).

## Architecture

```mermaid
flowchart TD
    L[Lahman CSVs] --> D[data.py: one row per player-season]
    D --> F[features.py: rates, lags, 3-season averages, past-only imputation]
    D --> MA[marcel.py: Marcel baseline]
    F --> M[model.py: Ridge primary, boosted trees, baselines, calibrated 80% ranges]
    M --> R[run.py: predictions, SHAP, aging, similarity, value]
    M --> B[backtest.py and compare.py: rolling 2011-2016, bootstrap, ablation, model comparison]
    R --> S[strategies.py: roster strategies incl. CVaR]
    R --> J[model.joblib]
    J --> API[api.py: FastAPI service] --> DK[Docker image]
    R --> E[export.py] --> UI[app/: dashboard, browser roster optimiser]
    B --> E
    S --> E
    R -. --mlflow .-> T[tracking.py: MLflow]
    B -. --mlflow .-> T
```

| Module | Role |
|---|---|
| `data.py` | load Lahman files, add stints together, main fielding position |
| `features.py` | efficiency metrics, past-only imputation, lags and 3-season averages; `player_features` for serving |
| `marcel.py` | Marcel projection |
| `model.py` | Ridge (primary), boosted trees with RFE, baselines, conformal 80% ranges, holdout evaluation |
| `explain.py` | exact SHAP values (linear and TreeSHAP) |
| `aging.py`, `similar.py`, `value.py` | aging curves, similar players, value above replacement |
| `optimize.py` | roster integer programs: expected value and CVaR |
| `strategies.py` | roster strategy backtests (two seasons and six) |
| `backtest.py`, `compare.py` | rolling-origin backtest, bootstrap, ablation, model comparison |
| `serving.py`, `api.py` | model bundle and FastAPI service |
| `tracking.py` | optional MLflow logging |
| `export.py` | dashboard data bundle |
| `fakedata.py`, `demo_model.py` | fake data for tests and CI |

## Reproducibility
- `requirements.txt` pins every library to the version behind the reported numbers (Python 3.12). An earlier
  unpinned pandas upgrade moved the headline result, which is why everything is pinned.
- Every model uses fixed random seeds; two full runs produced identical results.
- XGBoost is deliberately not a dependency: when installed it replaces scikit-learn's gradient boosting and
  changes the boosted model's numbers.
- Each pipeline stage writes its outputs to `results/`; the model bundle records the library versions it was
  trained with (`GET /model` shows them).
- Data: Lahman Baseball Database, 2025 edition, seasons 2007-2016.

## Dashboard
An interactive dashboard in `app/` shows the results. No extra packages are needed.

    python -m moneyballml.export              # writes app/data.js from results/ (no retraining)
    python -m http.server 8765 --directory app

Then open http://localhost:8765. You can also open `app/index.html` directly in a browser.

Ten tabs (**Backtesting** and **History** appear after `python -m moneyballml.backtest` and a re-export):
- **Model results**: test error for all four models, and the features RFE kept.
- **Predictions**: predicted vs actual Runs Created for every held-out hitter. Switch between
  the Ridge model, boosting, Marcel and the traditional-stats model, show the 80% ranges, and filter by season and position.
- **Roster builder**: drag the salary cap from $5M to $100M and pick a strategy (expected runs,
  balanced, protect the floor) to see the best 2016 roster, each player's 80% range, and how it compares
  with rosters picked by Marcel and by traditional stats.
- **Players**: search and sort every held-out hitter, including value above positional replacement. Click a player
  for his SHAP explanation, value above replacement and the most similar earlier players.
- **Compare**: up to four hitters side by side: projection and 80% range, Marcel, downside, range width,
  Runs Created per $1M, value above replacement, and what actually happened.
- **What-if**: build the best roster for a budget, then add injuries ("misses N games"), slumps ("N% below
  projection"), several underperformers at once, or a smaller cap. Shows the damage to the roster as picked and
  the roster you would pick knowing the scenario. Assumption, stated on the page: projected Runs Created scale
  with games, using last season's games as expected playing time; missed games are not refilled.
- **Trade simulator** (hypothetical): start from the best roster for a payroll, choose a player to replace and how
  much extra money is available, and see every affordable replacement ranked by the change in projected team
  Runs Created, with the change in floor, net payroll and what actually happened. There is no contract or
  trade-market data, so it says what a swap is worth on the numbers, not whether it could happen.
- **History**: pick a season from 2011-2016 and a budget, and see the roster each method (Ridge, boosting,
  Marcel, traditional stats) would have built from predictions trained only on earlier seasons, what it actually
  produced, and the best roster possible in hindsight. In 2016, across budgets, the methods reached 80-86% of the
  hindsight best.
- **Insights**: global SHAP feature importance, aging curves by position, replacement levels, and how well
  similar players forecast.
- **Backtesting**: error by season 2011-2016, bootstrap verdicts against each baseline, feature ablation,
  range coverage by group, and who the model covers.

The roster builder's rosters are computed ahead of time by `strategies.py`. The Compare, What-if, Trade simulator
and History tabs solve rosters live in the browser with `app/optimizer.js`, an exact dynamic program over the
budget in $1,000 steps (each salary rounded up, so a roster never exceeds the cap). A test checks it against the
SciPy integer program in Node, and on the real 2016 data it matches the Python rosters at all 39 budgets.

## Method
- Target: a hitter's basic Runs Created in the following season.
- Features: efficiency metrics (OBP, ISO, walk and strikeout rates, secondary average and more),
  one-season lags and three-season averages.
- Missed seasons are filled from earlier seasons only.
- Only position players with 100+ plate appearances in season t are modelled.
- Long careers are down-weighted in the tree models (Ridge is fit unweighted).
- Primary model: Ridge regression on all engineered features (standardised), alpha tuned with season-ordered
  cross-validation. Comparison model: recursive feature elimination and boosted trees, tuned the same way.
- The last two target seasons are held out and scored after tuning.
- Headline comparison: RMSE reduction against linear regression on traditional stats and against Marcel.
  A linear model on all features and a repeat-last-season baseline are reported too.
- Marcel (`marcel.py`): seasons t, t-1, t-2 weighted 5/4/3; component rates regressed toward the
  league with 1200 PA of league average; age adjustment around 29; projected PA = 0.5·PA(t) + 0.1·PA(t-1) + 200;
  Runs Created rebuilt from the projected components. Past seasons only.
- Prediction ranges: quantile gradient boosting at the 10th and 90th percentiles on the RFE features,
  fit on all training seasons but the last, then calibrated on that last season with
  conformalized quantile regression (a separate shift for each bound).
- Roster: 0/1 integer linear program (SciPy/HiGHS) with a salary cap and position slots. Risk-aware
  strategies maximise `pred - risk * (pred - floor)` with risk 0, 0.5 or 1, or a mean/CVaR objective
  linearised as in Rockafellar & Uryasev (2000).
- Model comparison: Ridge, Elastic Net, Random Forest and equal-weight ensembles against the boosted and
  linear models, all tuned inside the training seasons and scored on the same rolling seasons.

## Limitations
- Lahman has no injury logs. `games_missed` is a playing-time proxy.
- Only players who appear the following season are scored (survivorship bias): 10.6% of eligible
  player-seasons drop out this way.
- Rookies and players with little history are predicted less accurately, and their ranges cover less.
- Hitting only: no pitching or defence value. No real-time streaming.
- The roster backtest uses the target season's salary as cost.
