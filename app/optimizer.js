/* Exact roster optimiser for the browser (and Node, for tests).
 *
 * Same problem as moneyballml/optimize.py: pick 1 C, 1B, 2B, 3B, SS and 3 OF maximising total value
 * within a salary cap. Dynamic programming over the budget in $1,000 steps. Each salary is rounded UP
 * to the next $1,000, so a roster is never over the cap; when salaries are whole thousands the answer
 * is exactly optimal.
 *
 * Speed: a player is dropped if, at his position, enough other players (1, or 3 in the outfield) cost
 * no more and are worth at least as much, because he can never be needed. Outfield trios are then
 * enumerated directly and the five single positions are added one at a time.
 */
(function (root) {
  "use strict";
  const SLOTS = { C: 1, "1B": 1, "2B": 1, "3B": 1, SS: 1, OF: 3 };
  const UNIT = 1000;

  function prune(items, k) {
    items.sort((a, b) => a.c - b.c || b.v - a.v);
    const kept = [];
    for (const it of items) {
      let better = 0;
      for (const q of kept) if (q.v >= it.v) better++;
      if (better < k) kept.push(it);
    }
    return kept;
  }

  /**
   * players: array of objects with pos and salary; value(p) -> number or null (null = unavailable).
   * Returns { picks: [player...], cost, value } or null if no roster fits.
   */
  function optimise(players, budget, value, slots) {
    slots = slots || SLOTS;
    const B = Math.floor(budget / UNIT + 1e-9);
    const byPos = {};
    for (const pos in slots) byPos[pos] = [];
    for (const p of players) {
      if (!(p.pos in slots) || p.salary == null || !(p.salary >= 0)) continue;
      const v = value(p);
      if (v == null || !isFinite(v)) continue;
      const c = Math.ceil(p.salary / UNIT - 1e-9);
      if (c <= B) byPos[p.pos].push({ p, c, v });
    }
    for (const pos in slots) {
      byPos[pos] = prune(byPos[pos], slots[pos]);
      if (byPos[pos].length < slots[pos]) return null;
    }
    const NEG = -Infinity;
    const multi = Object.keys(slots).filter((pos) => slots[pos] > 1);
    const single = Object.keys(slots).filter((pos) => slots[pos] === 1);
    if (multi.length > 1 || (multi.length === 1 && slots[multi[0]] !== 3)) throw new Error("optimiser supports one 3-slot position");

    // Best set for the multi-slot position at each cost, then "cost <= b".
    let best = new Float64Array(B + 1).fill(NEG);
    let bestSet = new Array(B + 1).fill(null);
    if (multi.length) {
      const it = byPos[multi[0]], n = it.length;
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
        const cij = it[i].c + it[j].c;
        if (cij > B) continue;
        const vij = it[i].v + it[j].v;
        for (let k = j + 1; k < n; k++) {
          const c = cij + it[k].c;
          if (c > B) continue;
          const v = vij + it[k].v;
          if (v > best[c]) { best[c] = v; bestSet[c] = [i, j, k]; }
        }
      }
      for (let b = 1; b <= B; b++) if (best[b - 1] > best[b]) { best[b] = best[b - 1]; bestSet[b] = bestSet[b - 1]; }
    } else {
      best.fill(0);
    }

    // Add single-slot positions one by one: cur[b] = max over players (prev[b - c] + v).
    const args = [];
    let prev = best;
    for (const pos of single) {
      const it = byPos[pos];
      const cur = new Float64Array(B + 1).fill(NEG);
      const arg = new Int32Array(B + 1).fill(-1);
      for (let x = 0; x < it.length; x++) {
        const { c, v } = it[x];
        for (let b = c; b <= B; b++) {
          const val = prev[b - c] + v;
          if (val > cur[b]) { cur[b] = val; arg[b] = x; }
        }
      }
      args.push({ pos, arg });
      prev = cur;
    }
    if (!(prev[B] > NEG)) return null;

    // Reconstruct.
    const picks = [];
    let b = B;
    for (let s = args.length - 1; s >= 0; s--) {
      const { pos, arg } = args[s];
      const x = arg[b];
      const item = byPos[pos][x];
      picks.push(item.p);
      b -= item.c;
    }
    if (multi.length) for (const i of bestSet[b]) picks.push(byPos[multi[0]][i].p);
    const total = picks.reduce((s, p) => s + value(p), 0);
    return { picks, cost: picks.reduce((s, p) => s + p.salary, 0), value: total };
  }

  const api = { optimise, SLOTS, UNIT };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.MBOpt = api;
})(typeof window !== "undefined" ? window : globalThis);
