# MoneyballML

Uncertainty-aware player valuation and salary-constrained roster construction for MLB hitters,
evaluated on public data from 2007-2016.

[![CI](https://github.com/Abhijith-Reddy-ch/MoneyballML/actions/workflows/ci.yml/badge.svg)](https://github.com/Abhijith-Reddy-ch/MoneyballML/actions/workflows/ci.yml)

## The research question
Baseball teams build rosters under a salary cap with incomplete information about how players will perform.
Historical statistics describe the past, but a roster decision needs a forecast, an idea of how wrong that
forecast could be, and a way to turn forecasts into a lineup that fits the budget.

MoneyballML is a decision-support system that combines predictive modelling, uncertainty quantification,
player valuation and mathematical optimisation to answer three questions:

1. **Performance prediction:** how many Runs Created will a hitter produce next season?
2. **Prediction uncertainty:** how reliable is that estimate, and what range of outcomes is plausible?
3. **Roster optimisation:** under a salary cap, which eight-player lineup (C, 1B, 2B, 3B, SS and three OF)
   maximises a chosen objective?

Underneath them sits a research question: **do better player-level projections lead to better
salary-constrained roster decisions?** In this data, they did not reliably do so (see Key findings).

## Key contributions
1. **Predictive modelling with rigorous out-of-time evaluation.** Seven models are compared with season-by-season
   rolling evaluation, a paired bootstrap and feature ablation. Carefully engineered features with a
   regularised linear model (Ridge) beat gradient boosting, random forests and ensembles, and beat Marcel, the
   standard public projection system, in all six test seasons.
2. **Uncertainty-aware, explainable prediction.** Each projection comes with a conformally calibrated 80% range
   (validated by player group, with confidence intervals) and an exact SHAP explanation, plus aging curves,
   similar-player comparisons and value above positional replacement.
3. **Decision-making under constraints.** An integer-programming roster optimiser with seven picking strategies
   (including CVaR), backtested over 120 season-budget cases against a hindsight-optimal oracle, with sensitivity
   analysis and a salary-forecasting model that makes roster selection use only information available beforehand.

## Key findings
1. **Ridge beat Marcel in all six seasons from 2011 to 2016**, with pooled RMSE 23.10 against 25.11, an 8.0%
   reduction. A paired player-level bootstrap puts the RMSE difference at +1.58 to +2.49 Runs Created (95% interval).
2. **Features mattered more than model complexity.** Ridge was reliably better than gradient boosting
   (by 0.36 RMSE, interval +0.10 to +0.64) and random forests; two ensembles were statistically indistinguishable
   from Ridge but more complex. Each feature group added accuracy, from 24.68 RMSE (traditional stats) to 23.29.
3. **The 80% ranges are calibrated overall but not for every group.** They held 80.0% of outcomes (95% CI 78.4-81.6%,
   n = 2,393), and every season's interval contains 80%. They under-cover newcomers (73.2%), players aged 25 and
   under (75.5%) and part-timers (77.1%), whose intervals exclude 80%.
4. **Better player predictions did not reliably produce better rosters.** Across 120 season-budget cases, no
   strategy beat Ridge's expected-runs picks in more seasons than chance (best: 4 of 6, sign-test p = 0.69), and
   Ridge's own picks reached 77.0% of the oracle roster's actual production, against 78.6% for Marcel's.
   Only picking by traditional stats was consistently worse.
5. **Forward-looking roster selection needs a salary forecast.** The main roster experiments price players at
   their target-season salary, which is not known in advance. Pricing them at last season's salary instead produced
   rosters whose real payroll was a median 133% of the cap. A salary-forecasting model
   (unbiased, log RMSE 0.418 against 0.633) brings that to 101%, with only 27% of rosters more than 10% over.

## How the reported numbers fit together

| Number | What it is |
|---|---|
| **23.89** RMSE | Ridge on the **holdout**: target seasons 2015 and 2016 pooled (794 hitters), models trained on target seasons 2008-2014 (2,777 rows) |
| **23.10** RMSE | Ridge in the **rolling backtest**: each season 2011-2016 predicted by models trained only on earlier seasons, pooled over 2,393 hitters. Later seasons get more training data than the holdout, and the backtest has a smaller tuning grid, so the two numbers differ |
| **23.29** RMSE | **Feature ablation** set E5: plain linear regression (not Ridge) on all 55 features in the rolling seasons, with no tuning, so only the features change |
| **8.0%** | Pooled RMSE reduction against Marcel in the rolling backtest: (25.11 - 23.10) / 25.11 |
| **+1.58 to +2.49** | 95% bootstrap interval for RMSE(Marcel) - RMSE(Ridge), in Runs Created |
| **80.0%** | Share of the 2,393 rolling-backtest outcomes inside their calibrated 80% range (78.0% on the 2015-16 holdout) |
| **2,393** | Position players with 100+ PA in season t, a next season to score and a test season t+1 in 2011-2016 |
| **77-79%** | Each model-based picker's actual Runs Created as a share of the hindsight-optimal roster's, pooled over 120 season-budget cases |

## Data and evaluation design
- **Source:** Lahman Baseball Database (2025 edition), seasons 2007-2016: batting, fielding, salaries, birth years.
- **Population:** position players (main fielding position C, 1B, 2B, 3B, SS or OF) with at least 100 plate
  appearances in season t who also appear in season t+1. Stints with several teams are added together.
- **Target:** basic Runs Created in season t+1, (H + BB) x TB / (AB + BB).
- **No look-ahead:** every feature uses season t and earlier; missed seasons are filled from earlier seasons
  only (a test checks that changing future data never changes past features). Tuning uses season-ordered folds
  inside the training seasons.
- **Holdout:** train on target seasons 2008-2014 (2,777 rows), test on 2015-2016 (794 rows).
- **Rolling backtest:** for each test season Y from 2011 to 2016, train and tune on target seasons before Y,
  score Y. 2,393 player-seasons in total.

## Features (55)
- **Efficiency rates (10):** AVG, OBP, SLG, OPS, ISO, walk rate, strikeout rate, BABIP, secondary average,
  Runs Created per PA.
- **Volume (7):** games, PA, HR, RBI, runs, stolen bases, Runs Created.
- **History:** each of those 17 for last season and as a 3-season average (34 more).
- **Context (4):** age, seasons of history, seasons missed, games not played (a playing-time proxy; Lahman has no
  injury data).

## Models
Seven models were compared on identical player-seasons, plus three baselines:

| Model | Features | Tuning (season-ordered folds) |
|---|---|---|
| Linear regression | all 55 | none |
| **Ridge (primary)** | all 55, standardised | alpha from 1, 10, 100, 300, 1000, 3000 |
| Elastic Net | all 55, standardised | alpha from 0.01-0.5 |
| Random forest | all 55 | minimum leaf size 5 or 20 |
| Gradient boosting + RFE | 10-30 chosen by recursive feature elimination | feature count, trees, depth |
| Ensemble: linear + boosting | as its members | none (equal weights) |
| Ensemble: linear + forest + boosting | as its members | none (equal weights) |
| *Baselines:* Marcel, linear on traditional stats (AVG, HR, RBI, R, SB), repeat last season | | |

**Why Ridge.** Many features are strongly correlated (this season's, last season's and 3-season Runs Created;
runs; RBI; plate appearances). Plain least squares splits weight between correlated features unstably; Ridge's
penalty shrinks the coefficients toward each other and toward zero, which lowers variance at little cost in bias.
The rolling comparison supports this: Ridge (23.10) was reliably better than plain linear regression (23.29,
interval +0.05 to +0.31) and every tree model. Alpha is chosen inside the training seasons only; Ridge chose 100
in five of the six backtest seasons and 300 in one, and 100 for the holdout model, inside its grid.

**Largest standardised coefficients** of the holdout model (Runs Created per standard deviation of the feature;
intercept 46.9). Correlated features share and partly offset credit, so a single coefficient is not that
statistic's effect on its own.

| Feature | Coefficient | Feature | Coefficient |
|---|---|---|---|
| age | -6.07 | runs | +2.73 |
| Runs Created, 3-season average | +4.13 | PA, 3-season average | +2.48 |
| plate appearances | +3.78 | games, 3-season average | -2.46 |
| Runs Created | +3.36 | games, last season | -2.23 |
| Runs Created, last season | +3.23 | secondary average | +2.03 |
| Runs Created per PA | +2.78 | stolen bases, last season | -1.90 |

**Marcel** (`marcel.py`) is built from scratch: seasons t, t-1, t-2 weighted 5/4/3; component rates regressed
toward the league with 1,200 PA of league average; an age adjustment around 29; projected PA = 0.5·PA(t) +
0.1·PA(t-1) + 200; Runs Created rebuilt from the projected components. Two tests check it against hand-worked cases.

## Results

### Holdout (2015-2016)

| Model | RMSE (Runs Created) | Ridge's error reduction against it |
|---|---|---|
| **Ridge (primary)** | **23.89** | - |
| linear regression, all features | 23.84 | -0.2% |
| gradient boosting + RFE | 24.14 | +1.1% |
| Marcel | 25.35 | +5.8% |
| linear, traditional stats | 25.49 | +6.3% |
| repeat last season | 26.24 | +9.0% |

On these two seasons plain linear regression is 0.05 better than Ridge; over six seasons Ridge is reliably better,
which is why the model choice rests on the rolling backtest rather than one holdout.

### Rolling backtest, 2011-2016 (`python -m moneyballml.backtest`)

| Test season | Hitters | Ridge | Boosting + RFE | Linear, all features | Marcel | Linear, traditional | Repeat last season |
|---|---|---|---|---|---|---|---|
| 2011 | 389 | 23.09 | 23.97 | 23.56 | 25.44 | 24.22 | 26.17 |
| 2012 | 399 | 23.75 | 24.49 | 24.13 | 25.85 | 25.94 | 27.91 |
| 2013 | 405 | 22.79 | 22.73 | 23.06 | 24.56 | 23.85 | 25.76 |
| 2014 | 406 | 21.36 | 21.18 | 21.47 | 24.11 | 23.01 | 24.86 |
| 2015 | 396 | 22.95 | 23.41 | 22.95 | 25.33 | 25.13 | 26.49 |
| 2016 | 398 | 24.59 | 24.90 | 24.48 | 25.37 | 25.80 | 25.99 |
| **pooled** | **2,393** | **23.10** | **23.47** | **23.29** | **25.11** | **24.68** | **26.21** |

Ridge beat Marcel in every season, by 0.78 to 2.75 RMSE. Boosting was slightly better than Ridge in 2013 and 2014.

**Is the edge real?** A paired, player-level bootstrap. Each resample draws players with replacement and keeps
all of a drawn player's seasons together (a player can appear in several test seasons, so rows are not
independent). Both models are scored on exactly the same resampled rows, and the statistic is the difference in
pooled RMSE, RMSE(other) - RMSE(Ridge), in Runs Created. 2,000 resamples; 95% percentile intervals.

| Compared with | RMSE difference | 95% interval | Verdict |
|---|---|---|---|
| repeat last season | +3.11 (11.8%) | +2.57 to +3.63 | Ridge better |
| Marcel | +2.01 (8.0%) | +1.58 to +2.49 | Ridge better |
| linear, traditional stats | +1.57 (6.4%) | +1.21 to +1.94 | Ridge better |
| gradient boosting + RFE | +0.36 (1.6%) | +0.10 to +0.64 | Ridge better |
| linear regression, all features | +0.18 (0.8%) | +0.05 to +0.31 | Ridge better |

Every interval excludes zero, so the improvements are unlikely to be explained by which players happened to be sampled.

### Model comparison (`python -m moneyballml.compare`)

| Model | RMSE 2011-16 | Worse than Ridge by (95% interval) |
|---|---|---|
| **Ridge** | **23.10** | best |
| Ensemble: linear + boosting | 23.13 | -0.11 to +0.18 (indistinguishable) |
| Ensemble: linear + forest + boosting | 23.14 | -0.13 to +0.20 (indistinguishable) |
| Elastic Net | 23.18 | +0.01 to +0.14 |
| Linear regression | 23.29 | +0.05 to +0.31 |
| Gradient boosting + RFE | 23.47 | +0.10 to +0.64 |
| Random forest | 23.53 | +0.14 to +0.70 |

Ridge is the simplest model that no other model reliably beats, and it has the lowest error, so it is the primary
model throughout: predictions, explanations, value, rosters, the API and the dashboard.

### Feature ablation
The same rolling seasons, adding feature groups one step at a time. No feature selection or tuning, so only the
features change. Every set except E1 includes plate appearances, because the target is a season total.

| Set | Features | Count | Linear RMSE | Boosted RMSE |
|---|---|---|---|---|
| E1 | Traditional statistics | 5 | 24.68 | 25.01 |
| E2 | Efficiency statistics | 11 | 24.45 | 24.86 |
| E3 | Efficiency + age | 12 | 23.91 | 24.36 |
| E4 | Efficiency + age + history | 34 | 23.53 | 23.67 |
| E5 | All engineered features | 55 | 23.29 | 23.34 |

Age (E2 to E3) and multi-season history (E3 to E4) give the largest gains.

## Uncertainty: calibrated 80% ranges
Each prediction has an 80% range meant to contain the actual result 80% of the time (10% below, 10% above).

**How it is built, without leakage.** For each test season Y (each rolling fold, and the 2015-16 holdout):
1. Quantile gradient boosting models for the 10th and 90th percentiles are trained on target seasons up to Y-2.
2. Target season Y-1, which those models never saw, is used for conformalized quantile regression: on that
   season, measure how far actual results fall outside each bound and compute a finite-sample conformal shift
   for each bound separately.
3. The shifted bounds (widened where needed to contain the Ridge prediction) are applied to season Y, and coverage
   is measured on Y. Test seasons are never used to adjust anything. Calibration is redone in every fold.

On the holdout, calibration moved coverage from 74.7% to 78.0%. In the rolling backtest:

| Group | Hitters | Inside range | 95% CI | Below | Above |
|---|---|---|---|---|---|
| **All players** | 2,393 | **80.0%** | 78.4-81.6 | 9.2% | 10.7% |
| Age 25 and under | 535 | 75.5% | 71.7-79.0 | 8.6% | 15.9% |
| Age 26-29 | 911 | 79.3% | 76.5-81.8 | 9.1% | 11.6% |
| Age 30-33 | 655 | 84.3% | 81.3-86.9 | 9.0% | 6.7% |
| Age 34 and over | 292 | 81.2% | 76.3-85.2 | 11.3% | 7.5% |
| 100-299 PA (part-time) | 853 | 77.1% | 74.2-79.8 | 12.0% | 10.9% |
| 300-499 PA | 677 | 84.9% | 82.0-87.4 | 6.6% | 8.4% |
| 500+ PA (regular) | 863 | 79.0% | 76.2-81.6 | 8.6% | 12.4% |
| 1 season of history (newcomer) | 205 | 73.2% | 66.7-78.8 | 10.7% | 16.1% |
| 2 seasons | 288 | 76.4% | 71.2-80.9 | 11.8% | 11.8% |
| 3+ seasons (established) | 1,900 | 81.3% | 79.5-83.0 | 8.7% | 10.0% |

Wilson 95% intervals. Every individual season's interval contains 80% (78.8-81.8%). The method is calibrated
overall but not uniformly: young players and newcomers break out above their range too often, part-timers
fall below it too often, and the ranges are too wide for players aged 30-33 and for hitters with 300-499 PA.
Group-wise calibration (conditioning the conformal shift on these groups) is the natural next step.

## Explanations and player insights
**SHAP explanations.** Exact SHAP values for Ridge: with standardised inputs the model is
`intercept + sum of w_j (x_j - mean_j) / sd_j`, so each feature's contribution is its term in that sum, and the
base value (46.9 Runs Created) is the prediction for a player at the training average. A test checks these match
`shap.LinearExplainer` to within 1e-8, and the pipeline stops if any player's contributions do not add up to his
prediction. Largest mean absolute contributions over the 794 holdout hitters: age (4.7), plate appearances (3.2),
3-season Runs Created (3.1), Runs Created (2.6), last season's Runs Created (2.5).

**Aging curves** (`aging.py`). The delta method: the average change in Runs Created per 600 PA between
back-to-back seasons (100+ PA each), weighted by playing time and chained by age, for all hitters and by position
group (3,130 season pairs). In this sample, offensive production tends to peak early and decline across later
career stages. These are descriptive patterns, not causal or universal aging effects: the delta method is biased
downward at every step (players qualify for a pair after a good season and then regress toward their true level),
and players who decline and leave the league have no next season (survivor bias). Age itself is validated out of
time by the ablation (adding it cut linear RMSE from 24.45 to 23.91).

**Similar players** (`similar.py`). The 5 nearest earlier player-seasons on standardised age, OBP, ISO, walk and
strikeout rates, BABIP, Runs Created per PA and its recent change, using only seasons whose next season was already
known. Descriptive only: a forecast built from comparable players' next-season changes has RMSE 30.08, against 23.89
for Ridge on the same hitters.

**Value above replacement** (`value.py`). Replacement level at a position is the average projection of players
ranked just below the league's starters (30 teams: ranks 31-45 at C, 1B, 2B, 3B and SS; 91-135 in the outfield).
2016 levels: C 26.7, 1B 37.1, 2B 28.0, 3B 25.8, SS 27.8, OF 29.2 Runs Created.

## Roster decisions

### Key finding: player-level accuracy vs roster-level outcomes
Ridge improves individual projections over Marcel by 8%, yet that improvement did not translate into reliably
better rosters. Across six seasons and 120 season-budget cases, none of the strategies below beat Ridge's
expected-runs picks in more seasons than chance would give, and Marcel's picks did slightly better on average.
Roster outcomes depend on more than average projection error: eight players are chosen from the top of the
distribution under positional and salary constraints, so a few large surprises in either direction (breakouts,
lost playing time) move a roster's total more than small gains in average accuracy. The data cannot separate those
causes (there is no injury information), so this is a description of what happened, not an explanation of why.

### Strategies (`optimize.py`, `strategies.py`)
An integer program picks 1 C, 1B, 2B, 3B, SS and 3 OF to maximise an objective within the cap:
- **expected runs:** the Ridge projection (also with the boosted model's projection, as a comparison);
- **protect the floor:** the 10th-percentile bound; **balanced:** the midpoint of the two;
- **CVaR:** the average of the worst 20% of 300 simulated team seasons (each player drawn from a split normal
  fitted to his calibrated range, independently; linearised as in Rockafellar & Uryasev, 2000); **mean + CVaR:** half of each;
- **Marcel** and **traditional stats** projections.

### Six-season test (`python -m moneyballml.strategies --rolling`)
Each of 2011-2016 at every budget from $5M to $100M in $5M steps (120 cases), with predictions from models trained
only on earlier seasons. Rosters within a season share players, so whole seasons are the unit of the sign test.

| Players picked by | Mean actual RC | Worst case | Spots below floor | Seasons beating Ridge picks | Mean gap | Sign-test p |
|---|---|---|---|---|---|---|
| Marcel | 736.9 | 467.4 | 67 of 960 | 4 of 6 | +15.1 | 0.69 |
| expected runs (boosting) | 734.3 | 446.3 | 44 of 960 | 4 of 6 | +12.5 | 0.69 |
| balanced | 731.4 | 392.2 | 59 of 960 | 4 of 6 | +9.6 | 0.69 |
| mean + CVaR | 729.4 | 447.9 | 63 of 960 | 4 of 6 | +7.6 | 0.69 |
| CVaR | 724.3 | 429.6 | 66 of 960 | 4 of 6 | +2.5 | 0.69 |
| **expected runs (Ridge)** | 721.8 | 429.9 | 73 of 960 | - | - | - |
| protect the floor | 713.8 | 378.4 | 55 of 960 | 3 of 6 | -8.0 | 1.00 |
| traditional stats | 697.1 | 367.7 | 77 of 960 | 1 of 6 | -24.7 | 0.22 |

Gap to Ridge's picks by season: season-to-season swings reach 115 Runs Created, far larger than the differences
between strategies (full table in the dashboard's Backtesting tab and `results/strategies_rolling.json`).
A likely reason Ridge's picks trail boosting's slightly: Ridge shrinks its highest projections more (its top 10%
of holdout predictions were 10.2 Runs Created too low on average, against 6.4 for boosting), so it undervalues stars.

### Comparison with an oracle (`python -m moneyballml.analysis`)
The **oracle roster** maximises the runs players *actually* produced, under the same budget and positions. It uses
future outcomes and is not a feasible strategy; it marks the ceiling. For each picker, the share is the sum over a
season's 20 budgets of its roster's actual Runs Created divided by the same sum for the oracle.

| Picker | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | pooled |
|---|---|---|---|---|---|---|---|
| Marcel | 74.4% | 76.9% | 78.4% | 84.0% | 72.0% | 86.3% | 78.6% |
| Boosting | 77.5% | 74.3% | 78.5% | 80.1% | 74.5% | 85.2% | 78.3% |
| Ridge | 74.7% | 70.8% | 82.1% | 80.2% | 71.3% | 82.9% | 77.0% |
| Traditional stats | 77.2% | 69.3% | 78.9% | 78.8% | 62.7% | 79.5% | 74.4% |

### Salary information and the salary forecast
- The **performance model** uses only information available before the predicted season.
- The **main roster experiments** price each player at his salary *in the predicted season*, which is not known
  when a roster is built. They therefore evaluate retrospective, hypothetical selections.
- To make roster selection forward-looking, `salary.py` **forecasts each hitter's next-season salary** from
  information available beforehand: last season's salary, service time (seasons since MLB debut, which drives the
  minimum-salary, arbitration and free-agency phases), age, playing time, performance, position and the next
  season's league minimum. A gradient boosting model predicts the log change from last season's salary (or the
  league minimum), so "no change" is the default for players under multi-year contracts. It is evaluated out of
  time like the performance model: each season 2011-2016 is forecast by a model trained only on earlier seasons.

| Salary forecast, 2011-2016 (2,159 hitters) | Salary model | Last season's salary |
|---|---|---|
| log RMSE | **0.418** | 0.633 |
| mean absolute error | **$1.15M** | $1.23M |
| within 25% of actual | **63.2%** | 60.2% |
| median forecast / actual | **1.00** (unbiased) | 0.92 (8% low) |
| median absolute % error | 17.5% | **15.4%** |
| arbitration years (4-6 seasons): median abs % error | **21.2%** | 36.1% |
| pre-arbitration (1-3 seasons): median abs % error | 11.2% | **3.2%** |

The forecast is much better on large misses (above all arbitration raises) and is unbiased. Last season's salary
has the lower *median* error because it is exactly right whenever a contract does not change, which is common for
players at the minimum and veterans on multi-year deals.

**Rosters priced with forward-looking costs** (six seasons, 120 season-budget cases), each roster's *real*
target-season payroll checked against the cap:

| Pricing used to pick the roster | Real payroll, median (% of cap) | 90th percentile | Over the cap | Over by more than 10% |
|---|---|---|---|---|
| last season's salary (league minimum if none) | 133% | 238% | 81.5% | 74.0% |
| **salary forecast** | **101%** | **124%** | **52.5%** | **27.3%** |

With forecast prices, selections are genuinely forward-looking and land close to the cap. Ridge's picks produced
708.2 actual Runs Created on average against 721.8 with known salaries (keeping
6.2 of 8 players), the honest cost of not knowing next season's pay. Being over the cap about half the
time is what an unbiased forecast implies; a real front office would hold back a safety margin.

### Sensitivity (2016 holdout, expected-runs roster at $10M-$80M)

| Change | Players kept (of 8) | Change in actual RC |
|---|---|---|
| cap 10% lower | 7.2 | +5.9 |
| cap 10% higher | 7.0 | +5.4 |
| projections perturbed by ±5% noise (200 draws) | 6.4 | +19.1 |
| floor strategy with ranges 50% wider | 4.8 | -41.3 |

Expected-runs rosters are stable to small cap changes and moderately sensitive to projection noise; the floor
strategy is fragile, changing about half its roster when the ranges widen. Replacement level does not affect
selection: every strategy fills fixed position slots, so subtracting a per-position constant leaves the choice unchanged.

A first, two-season version of the strategy test (2015-16 only, `python -m moneyballml.strategies`) gave different
rankings depending on which model supplied the projections; the six-season test above supersedes it.

## Dashboard
An interactive dashboard in `app/`, grouped into five sections:

| Section | Tabs |
|---|---|
| **Overview** | Model results |
| **Player intelligence** | Predictions, Players, Compare, **Playground** (edit a player's stats and watch the model respond), Insights (feature importance, aging curves, replacement levels) |
| **Roster lab** | Roster builder (strategies incl. CVaR, value above replacement) |
| **Simulation lab** | What-if (injuries, slumps, cap cuts), Trade simulator (hypothetical), History (relive 2011-2016 against the oracle) |
| **Research** | Backtesting (per-season results, bootstrap, model comparison, ablation, calibration by group, strategy tests) |

Interactive features:
- **Model playground.** Pick a hitter and drag sliders for last season's games, at-bats, hits, doubles, triples,
  home runs, walks, strikeouts, stolen bases, runs, RBI and age. The projection and its exact SHAP explanation
  update as you drag, with the original contributions shown as outlines. This is the real Ridge model running in
  the browser: `export.py` ships its coefficients and each hitter's stat line, the page rebuilds the 55 features with
  the same formulas as `features.py`, and a test checks the result matches the pipeline (in the browser it matches
  for all 794 hitters). The 80% range comes from boosted models that run only in Python, so it is not recomputed for
  edited stats.
- **Find any player from anywhere.** A search box in the header (press `/`) and every player name, chart dot and
  lineup row open the same side panel: projection, range, actual result, value above replacement, explanation,
  similar players, and buttons to open the player in the playground or add him to Compare.
- **Motion that shows change.** *Play seasons* draws the 2011-2016 backtest one season at a time with a running
  score against Marcel; *Play budgets* sweeps the roster builder's cap, marking players who join and leave, with
  the totals counting to their new values; *Play 2011-2016* steps the History tab through the seasons. Motion is
  turned off for people whose system asks for reduced motion.

    python -m moneyballml.export              # writes app/data.js from results/ (no retraining)
    python -m http.server 8765 --directory app

Then open http://localhost:8765. Live rosters in the Compare, What-if, Trade and History tabs come from
`app/optimizer.js`, an exact dynamic program over the budget in $1,000 steps (salaries rounded up, so a roster never
exceeds the cap). A test checks it against the SciPy integer program in Node; on the real 2016 data it matches the
Python rosters at all 39 budgets.

## Running it
Download the Lahman Baseball Database (comma-delimited) from https://sabr.org/lahman-database/ and copy
`Batting.csv`, `People.csv`, `Salaries.csv` and `Fielding.csv` into `data/`.

    pip install -r requirements.txt                                # exact versions behind the numbers above (Python 3.12)
    python -m pytest -q                                            # 32 tests on generated fake data
    python -m moneyballml.run --data data                          # holdout model, ranges, SHAP, insights, model bundle (~8 min)
    python -m moneyballml.backtest --data data                     # rolling 2011-2016 backtest, bootstrap, ablation (~20 min)
    python -m moneyballml.compare --data data                      # seven-model comparison (~10 min, after backtest)
    python -m moneyballml.strategies                               # two-season roster strategies (~15 min, after run)
    python -m moneyballml.strategies --rolling                     # six-season roster strategies (~30 min, after backtest)
    python -m moneyballml.analysis --data data                     # oracle, salary forecast, sensitivity, CIs (~10 min)
    python -m moneyballml.export                                   # dashboard data

Outputs in `results/`: `metrics.json`, `predictions.csv`, `model.joblib`, `insights.json`, `backtest.json`,
`backtest_predictions.csv`, `models.json`, `strategies.json`, `strategies_rolling.json`, `analysis.json`,
`undervalued.csv`, `roster.csv`. The export refuses a `strategies.json` built from older predictions.

## Engineering

### Prediction service (FastAPI)

    uvicorn moneyballml.api:app --port 8000          # interactive docs at http://localhost:8000/docs

| Endpoint | What it does |
|---|---|
| `GET /health` | service status and whether a model is loaded |
| `GET /model` | model, Ridge alpha, training seasons, test error, range coverage, library versions |
| `POST /predict` | next-season projection from a player's batting lines: Ridge prediction, calibrated 80% range, SHAP contributions, warnings |
| `GET /projections?season=&position=&limit=` | held-out projections, best first |
| `GET /players/{player_id}` | one player's held-out projections |
| `POST /roster` | best roster for a season and budget (`expected` or `floor` strategy) |

    curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"birth_year": 1991, "position": "OF",
      "seasons": [{"yearID": 2015, "G": 159, "AB": 575, "H": 172, "2B": 32, "3B": 6, "HR": 41, "BB": 92, "SO": 158,
                   "HBP": 10, "SF": 5, "SB": 11, "CS": 7}]}'

`/predict` builds features with the same code as training (`features.player_features`); a test sends held-out
players' raw batting lines through the API and checks the projection, range and explanation match the pipeline's to
within 1e-6. Inputs are validated (hits cannot exceed at-bats, for example), and the response warns when the last
season has fewer than 100 plate appearances. Training counted seasons from 2007; send every season since then for
the closest match.

### Docker

    python -m moneyballml.run --data data      # creates results/model.joblib and results/predictions.csv
    docker build -t moneyballml .
    docker run --rm -p 8000:8000 moneyballml

Run-time libraries only (`requirements-api.txt`), at the versions the model was trained with; non-root user; health
check. Verified with Docker 29.6.2: the image builds, the health check reports healthy, and `/predict` in the
container returns the pipeline's 2016 projection for Mike Trout (114.1922 Runs Created). On Windows, Docker Desktop
needs WSL 2 (`wsl --install` as administrator, then restart). If it fails to start with "remove
...\Docker\run\dockerInference: The file cannot be accessed by the system", quit Docker Desktop, rename
`%LOCALAPPDATA%\Docker\run` and start it again.

### Experiment tracking (MLflow)

    pip install -r requirements-tracking.txt
    python -m moneyballml.run --data data --mlflow                 # also: backtest --mlflow, compare --mlflow
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Records settings, metrics and output files (model bundle, `metrics.json`, `backtest.json`, `models.json`).
Optional: MLflow is only imported when `--mlflow` is given.

### Continuous integration
`.github/workflows/ci.yml` runs on every push and pull request: the full test suite (fake data generated on the
fly, since the Lahman files are not in the repository; Node.js for the browser optimiser's test), and a Docker build
with a health-check smoke test using a stand-in model trained on fake data (`python -m moneyballml.demo_model`).

### Architecture

```mermaid
flowchart TD
    L[Lahman CSVs] --> D[data.py: one row per player-season]
    D --> F[features.py: rates, lags, 3-season averages, past-only imputation]
    D --> MA[marcel.py: Marcel baseline]
    F --> M[model.py: Ridge primary, boosted trees, baselines, calibrated 80% ranges]
    M --> R[run.py: predictions, SHAP, aging, similarity, value]
    M --> B[backtest.py and compare.py: rolling 2011-2016, bootstrap, ablation, model comparison]
    R --> S[strategies.py: roster strategies incl. CVaR]
    B --> S
    B --> AN[analysis.py: oracle, salary pricing, sensitivity, CIs]
    D --> SA[salary.py: salary forecast] --> AN
    S --> AN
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
| `salary.py` | next-season salary forecasting (out of time) |
| `analysis.py` | oracle comparison, forward-looking salary pricing, sensitivity, Ridge coefficients, coverage CIs |
| `serving.py`, `api.py` | model bundle and FastAPI service |
| `tracking.py` | optional MLflow logging |
| `export.py` | dashboard data bundle |
| `fakedata.py`, `demo_model.py` | fake data for tests and CI |

### Reproducibility
- `requirements.txt` pins every library to the version behind the reported numbers (Python 3.12). An earlier
  unpinned pandas upgrade moved the headline result, which is why everything is pinned.
- Every model uses fixed random seeds; repeated full runs produced identical results.
- XGBoost is deliberately not a dependency: when installed it replaces scikit-learn's gradient boosting.
- Every number in this README is produced by the commands above; the model bundle records the library versions
  it was trained with (`GET /model` shows them).

## Limitations
- **Salary:** the main roster experiments use target-season salaries and are retrospective; the forecast-priced
  version is forward-looking but its rosters exceed the cap about half the time. Lahman has salaries for 90% of the
  scored hitters; the rest cannot be picked. Contract lengths are not in Lahman, which limits the salary model.
- **No injury or playing-time data:** `games_missed` is a proxy, and the what-if simulator's playing-time
  assumptions are stated on the page.
- **Survivorship:** only players who appear the following season are scored; 10.6% of eligible player-seasons drop
  out this way, so results describe players who stayed in the majors.
- **Uneven calibration:** the 80% ranges under-cover newcomers, young players and part-timers (see the table above).
- **CVaR scenarios** draw players independently, which understates shared risk such as a league-wide offence change.
- **Scope:** hitting only (no pitching or defence); basic Runs Created rather than modern measures such as wOBA or
  WAR; one public dataset and one decade.
