"""Pick a roster maximising predicted value under a salary cap (0/1 integer LP)."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

SLOTS = {"C": 1, "1B": 1, "2B": 1, "3B": 1, "SS": 1, "OF": 3}


def best_roster(players, budget, slots=SLOTS, value="pred", cost="target_salary"):
    p = players.dropna(subset=[value, cost, "POS"])
    p = p[p.POS.isin(slots)].reset_index(drop=True)
    rows = [p[cost].to_numpy(float)]
    low, high = [0], [budget]
    for pos, n in slots.items():
        rows.append((p.POS == pos).to_numpy(float))
        low.append(n)
        high.append(n)
    res = milp(c=-p[value].to_numpy(float), integrality=np.ones(len(p)), bounds=Bounds(0, 1),
               constraints=LinearConstraint(np.vstack(rows), low, high))
    if not res.success:
        raise ValueError(f"No feasible roster under budget {budget:,.0f}")
    return p[res.x > 0.5]


def cvar_roster(players, scenarios, budget, alpha=0.2, weight=1.0, slots=SLOTS, cost="target_salary"):
    """Maximise (1 - weight) * E[team runs] + weight * CVaR_alpha(team runs).

    CVaR_alpha is the average team total over the worst alpha share of scenarios.
    `scenarios` is an (n_players x n_scenarios) array of simulated Runs Created, rows aligned
    with `players`. Linearised as in Rockafellar & Uryasev (2000):
        CVaR = max over eta of  eta - 1/(alpha*S) * sum_s max(0, eta - team_total_s)
    Variables: x (0/1 per player), eta (free), u_s >= 0 with u_s >= eta - team_total_s.
    """
    keep = players[["POS", cost]].notna().all(axis=1).to_numpy() & players.POS.isin(slots).to_numpy()
    p = players[keep].reset_index(drop=True)
    R = np.asarray(scenarios, float)[keep]
    n, S = R.shape
    c = np.concatenate([-(1 - weight) * R.mean(axis=1), [-weight], np.full(S, weight / (alpha * S))])

    rows, low, high = [], [], []
    def add(row, lo, hi):
        rows.append(row); low.append(lo); high.append(hi)
    add(np.concatenate([p[cost].to_numpy(float), [0], np.zeros(S)]), 0, budget)
    for pos, k in slots.items():
        add(np.concatenate([(p.POS == pos).to_numpy(float), [0], np.zeros(S)]), k, k)
    # u_s - eta + R[:, s] . x >= 0
    scen = np.hstack([R.T, -np.ones((S, 1)), np.eye(S)])
    A = np.vstack([np.vstack(rows), scen])
    lo = np.concatenate([low, np.zeros(S)])
    hi = np.concatenate([high, np.full(S, np.inf)])
    integrality = np.concatenate([np.ones(n), np.zeros(1 + S)])
    bounds = Bounds(np.concatenate([np.zeros(n), [-np.inf], np.zeros(S)]),
                    np.concatenate([np.ones(n), [np.inf], np.full(S, np.inf)]))
    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, lo, hi),
               options=dict(time_limit=60, mip_rel_gap=1e-4))
    if res.x is None:
        raise ValueError(f"No feasible roster under budget {budget:,.0f}")
    return p[res.x[:n] > 0.5]
