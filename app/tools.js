/* Compare, What-if, Trade simulator and History tabs.
 * Uses helpers the main page shares on window.MB and the exact roster optimiser in optimizer.js.
 */
(function () {
  "use strict";
  const MB = window.MB;
  if (!MB || !MB.D || !window.MBOpt) return;
  const { D, $, el, txt, esc, money, fmt1, showTip, hideTip, niceTicks, fillSelect, tableHTML, players, POS, PRIMARY } = MB;
  const optimise = window.MBOpt.optimise;
  const SEASONS = [...new Set(players.map((p) => p.year))].sort();
  const LAST = SEASONS[SEASONS.length - 1];
  const BUDGETS = []; for (let b = 5; b <= 100; b += 2.5) BUDGETS.push(b * 1e6);
  const signed = (d, nd = 1) => (d == null || isNaN(d) ? "–" : (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(nd));
  const byPos = (a, b) => POS.indexOf(a.pos) - POS.indexOf(b.pos) || (b.pred || 0) - (a.pred || 0);
  const pool = (year) => players.filter((p) => p.year === year && p.salary != null);
  const budgetOpts = (sel, val) => fillSelect(sel, BUDGETS.map((b) => [String(b), money(b)]), String(val));
  const seasonOpts = (sel, list, val) => fillSelect(sel, list.map((y) => [String(y), y]), String(val));
  const tile = (label, value, hint, cls) => '<div class="tile"><div class="label">' + label + '</div><div class="value' + (cls ? " " + cls : "") + '">' + value + '</div><div class="hint">' + (hint || "") + "</div></div>";

  // A small type-ahead: shows matching players under an input, calls onPick(player).
  function attachSuggest(input, box, getPool, onPick) {
    function show() {
      const q = input.value.trim().toLowerCase();
      if (q.length < 2) { box.hidden = true; return; }
      const hits = getPool().filter((p) => p.name.toLowerCase().includes(q)).sort((a, b) => (b.pred || 0) - (a.pred || 0)).slice(0, 8);
      box.innerHTML = hits.length ? hits.map((p, i) => '<button type="button" data-i="' + i + '">' + esc(p.name) + ' <span class="muted">' + p.pos + " · " + money(p.salary) + "</span></button>").join("")
        : '<div class="empty" style="padding:8px 10px">No match</div>';
      box.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { onPick(hits[+b.dataset.i]); input.value = ""; box.hidden = true; }));
      box.hidden = false;
    }
    input.addEventListener("input", show);
    input.addEventListener("focus", show);
    input.addEventListener("keydown", (e) => { if (e.key === "Escape") box.hidden = true; if (e.key === "ArrowDown") { const f = box.querySelector("button"); if (f) { e.preventDefault(); f.focus(); } } });
    document.addEventListener("click", (e) => { if (!box.contains(e.target) && e.target !== input) box.hidden = true; });
  }

  // ---------------- Compare ----------------
  const cmp = { year: LAST, ids: pool(LAST).slice().sort((a, b) => b.pred - a.pred).slice(0, 3).map((p) => p.id) };
  seasonOpts($("#cmpSeason"), SEASONS, cmp.year);
  $("#cmpSeason").addEventListener("change", (e) => {
    cmp.year = +e.target.value;
    const ids = new Set(pool(cmp.year).map((p) => p.id));
    cmp.ids = cmp.ids.filter((id) => ids.has(id));
    if (!cmp.ids.length) cmp.ids = pool(cmp.year).slice().sort((a, b) => b.pred - a.pred).slice(0, 3).map((p) => p.id);
    renderCompare();
  });
  attachSuggest($("#cmpSearch"), $("#cmpSuggest"), () => pool(cmp.year).filter((p) => !cmp.ids.includes(p.id)), (p) => {
    cmp.ids = cmp.ids.concat(p.id).slice(-4); renderCompare();
  });
  MB.compareAdd = (id, year) => {
    cmp.year = year; $("#cmpSeason").value = String(year);
    cmp.ids = cmp.ids.filter((x) => players.some((p) => p.id === x && p.year === year));
    if (!cmp.ids.includes(id)) cmp.ids = cmp.ids.concat(id).slice(-4);
  };
  function renderCompare() {
    const list = cmp.ids.map((id) => players.find((p) => p.id === id && p.year === cmp.year)).filter(Boolean);
    $("#cmpChips").innerHTML = list.map((p) => '<span class="chip">' + esc(p.name) + '<button type="button" aria-label="Remove ' + esc(p.name) + '" data-id="' + esc(p.id) + '">×</button></span>').join("");
    $("#cmpChips").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { cmp.ids = cmp.ids.filter((id) => id !== b.dataset.id); renderCompare(); }));
    const box = $("#cmpChart"); box.innerHTML = "";
    if (!list.length) { box.innerHTML = '<p class="empty">Add a player to compare.</p>'; $("#cmpTable").innerHTML = ""; return; }
    const W = Math.max(box.clientWidth, 320), rowH = 44, left = Math.min(170, W * 0.35), right = 24, top = 6, H = top + list.length * rowH + 28;
    const max = Math.ceil(Math.max(...list.flatMap((p) => [p.hi, p.actual, p.marcel, p.pred].filter((v) => v != null))) / 25) * 25;
    const x = (v) => left + (v / max) * (W - left - right);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Player comparison" }, box);
    niceTicks(0, max, 6).forEach((t) => {
      el("line", { x1: x(t), x2: x(t), y1: top, y2: H - 28, stroke: "var(--grid)" }, svg);
      txt(t, { x: x(t), y: H - 10, "text-anchor": "middle" }, svg);
    });
    list.forEach((p, i) => {
      const y = top + i * rowH + rowH / 2;
      txt(p.name, { x: left - 10, y: y + 4, "text-anchor": "end", class: "lbl" }, svg);
      el("rect", { x: x(p.lo), y: y - 6, width: Math.max(x(p.hi) - x(p.lo), 2), height: 12, rx: 6, fill: "var(--s1)", "fill-opacity": 0.22 }, svg);
      if (p.marcel != null) el("line", { x1: x(p.marcel), x2: x(p.marcel), y1: y - 10, y2: y + 10, stroke: "var(--s2)", "stroke-width": 2 }, svg);
      el("circle", { cx: x(p.pred), cy: y, r: 6, fill: "var(--s1)", stroke: "var(--surface)", "stroke-width": 2 }, svg);
      if (p.actual != null) el("circle", { cx: x(p.actual), cy: y, r: 5, fill: "none", stroke: "var(--ink)", "stroke-width": 2 }, svg);
      const hit = el("rect", { x: 0, y: y - rowH / 2, width: W, height: rowH, fill: "transparent", "data-player": p.id + "|" + p.year }, svg);
      hit.addEventListener("mousemove", (e) => showTip(e, p.name, [["Prediction", fmt1(p.pred)], ["80% range", fmt1(p.lo) + " – " + fmt1(p.hi)], ["Marcel", fmt1(p.marcel)], ["Actual", fmt1(p.actual)]]));
      hit.addEventListener("mouseleave", hideTip);
    });
    txt("Runs Created, " + cmp.year, { x: (left + W - right) / 2, y: H, "text-anchor": "middle", class: "lbl" }, svg);

    const rows = [
      ["Position", (p) => p.pos],
      ["Age in season", (p) => (p.age == null ? "–" : p.age + 1)],
      ["Salary", (p) => money(p.salary)],
      ["Projected Runs Created", (p) => fmt1(p.pred), "max"],
      ["80% range", (p) => fmt1(p.lo) + "–" + fmt1(p.hi)],
      ["Downside (projection − floor)", (p) => fmt1(p.pred - p.lo), "min"],
      ["Range width (risk)", (p) => fmt1(p.hi - p.lo), "min"],
      ["Projected RC per $1M", (p) => (p.salary ? (p.pred / (p.salary / 1e6)).toFixed(1) : "–"), "max", (p) => (p.salary ? p.pred / p.salary : null)],
      ["Above replacement", (p) => signed(p.var), "max", (p) => p.var],
      ["Above replacement per $1M", (p) => (p.var_per_m == null ? "–" : p.var_per_m.toFixed(1)), "max", (p) => p.var_per_m],
      ["Marcel", (p) => fmt1(p.marcel)],
      ["Actual (what happened)", (p) => fmt1(p.actual)],
    ];
    const head = "<thead><tr><th></th>" + list.map((p) => "<th class='num'>" + esc(p.name) + "</th>").join("") + "</tr></thead>";
    const body = rows.map(([label, f, best, num]) => {
      let bi = -1;
      if (best && list.length > 1) {
        const vals = list.map((p) => { const v = num ? num(p) : parseFloat(String(f(p)).replace("−", "-").replace("+", "")); return v == null || isNaN(v) ? null : v; });
        const ok = vals.filter((v) => v != null);
        if (ok.length) { const target = best === "max" ? Math.max(...ok) : Math.min(...ok); bi = vals.indexOf(target); }
      }
      return "<tr><td>" + label + "</td>" + list.map((p, i) => "<td class='num'>" + (i === bi ? "<b>" + f(p) + "</b>" : f(p)) + "</td>").join("") + "</tr>";
    }).join("");
    $("#cmpTable").innerHTML = head + "<tbody>" + body + "</tbody>";
    $("#cmpNote").textContent = "Bold marks the best value in each row where one direction is clearly better. Projections are from the " + PRIMARY +
      " model; replacement level is the average projection of players just below the league's starters at the same position.";
  }
  MB.render.compare = renderCompare;

  // ---------------- What-if ----------------
  const wi = { year: LAST, budget: 40e6, cap: 1, scen: [] };
  seasonOpts($("#wiSeason"), SEASONS, wi.year);
  budgetOpts($("#wiBudget"), wi.budget);
  fillSelect($("#wiCap"), [["1", "No change"], ["0.9", "10% smaller"], ["0.8", "20% smaller"], ["0.7", "30% smaller"], ["0.5", "Half"]], "1");
  $("#wiSeason").addEventListener("change", (e) => { wi.year = +e.target.value; wi.scen = []; renderWhatIf(); });
  $("#wiBudget").addEventListener("change", (e) => { wi.budget = +e.target.value; renderWhatIf(); });
  $("#wiCap").addEventListener("change", (e) => { wi.cap = +e.target.value; renderWhatIf(); });
  $("#wiClear").addEventListener("click", () => { wi.scen = []; wi.cap = 1; $("#wiCap").value = "1"; renderWhatIf(); });
  attachSuggest($("#wiSearch"), $("#wiSuggest"), () => pool(wi.year).filter((p) => !wi.scen.some((s) => s.id === p.id)), (p) => {
    wi.scen.push({ id: p.id, kind: "games", amt: 30 }); renderWhatIf();
  });
  const baseRoster = () => optimise(pool(wi.year), wi.budget, (p) => p.pred);
  function presets() {
    const base = baseRoster(); if (!base) return [];
    const top = base.picks.slice().sort((a, b) => b.pred - a.pred);
    return [
      ["Best player misses 30 games", () => { wi.scen = [{ id: top[0].id, kind: "games", amt: 30 }]; }],
      ["Two best players 20% below projection", () => { wi.scen = top.slice(0, 2).map((p) => ({ id: p.id, kind: "pct", amt: 20 })); }],
      ["Whole roster 10% below projection", () => { wi.scen = top.map((p) => ({ id: p.id, kind: "pct", amt: 10 })); }],
      ["Cap cut by 20%", () => { wi.scen = []; wi.cap = 0.8; $("#wiCap").value = "0.8"; }],
    ];
  }
  function factor(p) {
    let f = 1;
    for (const s of wi.scen) if (s.id === p.id) {
      if (s.kind === "games") f *= Math.max(0, 1 - s.amt / Math.max(p.g || 150, 1));
      else f *= Math.max(0, 1 - s.amt / 100);
    }
    return f;
  }
  function lineup(picks, valueOf, compareTo) {
    const ids = new Set((compareTo || []).map((p) => p.id));
    const rows = picks.slice().sort(byPos).map((p) => {
      const cls = compareTo && !ids.has(p.id) ? " class='in'" : "";
      return "<tr" + cls + " data-player='" + esc(p.id + "|" + p.year) + "'><td><span class='pos'>" + p.pos + "</span></td><td>" + esc(p.name) + "</td><td class='num'>" + money(p.salary) + "</td><td class='num'>" + fmt1(p.pred) + "</td><td class='num'>" + fmt1(valueOf(p)) + "</td></tr>";
    });
    return "<thead><tr><th>Pos</th><th>Player</th><th class='num'>Salary</th><th class='num'>Projected</th><th class='num'>In scenario</th></tr></thead><tbody>" + rows.join("") + "</tbody>";
  }
  function renderWhatIf() {
    $("#wiPresets").innerHTML = '<span class="muted">Presets:</span>' + presets().map(([label], i) => '<button type="button" class="theme" data-i="' + i + '">' + label + "</button>").join("");
    const ps = presets();
    $("#wiPresets").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { ps[+b.dataset.i][1](); renderWhatIf(); }));
    const all = pool(wi.year);
    $("#wiScenarios").innerHTML = wi.scen.map((s, i) => {
      const p = all.find((q) => q.id === s.id);
      return '<div class="scenario"><b>' + esc(p ? p.name : s.id) + '</b><span class="muted">' + (p ? p.pos + ", projected " + fmt1(p.pred) + ", " + (p.g || "?") + " games last season" : "") + "</span>" +
        '<select data-i="' + i + '" class="wiKind" aria-label="Scenario type"><option value="games"' + (s.kind === "games" ? " selected" : "") + '>misses games</option><option value="pct"' + (s.kind === "pct" ? " selected" : "") + ">performs % below projection</option></select>" +
        '<input type="number" min="0" max="' + (s.kind === "games" ? 162 : 100) + '" step="' + (s.kind === "games" ? 5 : 5) + '" value="' + s.amt + '" data-i="' + i + '" class="wiAmt" aria-label="Amount">' +
        '<span class="muted">' + (s.kind === "games" ? "games" : "%") + "</span>" + '<button type="button" class="theme" data-i="' + i + '">Remove</button></div>';
    }).join("");
    $("#wiScenarios").querySelectorAll(".wiKind").forEach((x) => x.addEventListener("change", () => { const s = wi.scen[+x.dataset.i]; s.kind = x.value; s.amt = s.kind === "games" ? 30 : 20; renderWhatIf(); }));
    $("#wiScenarios").querySelectorAll(".wiAmt").forEach((x) => x.addEventListener("change", () => { wi.scen[+x.dataset.i].amt = Math.max(0, +x.value || 0); renderWhatIf(); }));
    $("#wiScenarios").querySelectorAll("button").forEach((x) => x.addEventListener("click", () => { wi.scen.splice(+x.dataset.i, 1); renderWhatIf(); }));
    $("#wiAssume").textContent = "Assumptions: a player's projected Runs Created scale with games played, using last season's games as his expected playing time (Lahman has no playing-time projections), so missing N of G games removes N/G of his projection. Missed games are not filled by a bench player. \"% below projection\" scales the whole projection. Players outside the scenario keep their projections.";

    const base = baseRoster();
    if (!base) { $("#wiTiles").innerHTML = tile("No roster fits", "–", "Try a larger budget"); $("#wiBase").innerHTML = ""; $("#wiNew").innerHTML = ""; return; }
    const adj = (p) => p.pred * factor(p);
    const after = base.picks.reduce((s, p) => s + adj(p), 0);
    const cap = wi.budget * wi.cap;
    const re = optimise(all, cap, adj);
    const overCap = base.cost > cap;
    $("#wiTiles").innerHTML = [
      tile("Planned roster, projected", fmt1(base.value), money(base.cost) + " of " + money(wi.budget)),
      tile("Same roster, in the scenario", fmt1(after), signed(after - base.value) + " Runs Created" + (overCap ? " · over the new cap by " + money(base.cost - cap) : ""), after < base.value ? "down" : ""),
      tile("Re-optimised for the scenario", re ? fmt1(re.value) : "–", re ? money(re.cost) + " of " + money(cap) : "No roster fits the new cap"),
      tile("Recovered by re-optimising", re ? signed(re.value - after) : "–", "versus keeping the planned roster" + (overCap ? " (which no longer fits)" : ""), re && re.value - after > 0 ? "up" : ""),
    ].join("");
    $("#wiBaseNote").textContent = "Best roster for " + money(wi.budget) + " by projected Runs Created, before the scenario.";
    $("#wiBase").innerHTML = lineup(base.picks, adj);
    $("#wiNewNote").textContent = re ? "Best roster for " + money(cap) + " knowing the scenario in advance. New players are marked +." : "";
    $("#wiNew").innerHTML = re ? lineup(re.picks, adj, base.picks) : "<tbody><tr><td class='empty'>No roster fits this cap.</td></tr></tbody>";
  }
  MB.render.whatif = renderWhatIf;

  // ---------------- Trade simulator ----------------
  const tr = { year: LAST, budget: 40e6, pos: "2B", outId: null, extra: 5e6, free: true, auto: true };
  seasonOpts($("#trSeason"), SEASONS, tr.year);
  budgetOpts($("#trBudget"), tr.budget);
  fillSelect($("#trPos"), POS.map((p) => [p, p]), tr.pos);
  fillSelect($("#trExtra"), [0, 1, 2, 5, 10, 15, 20].map((m) => [String(m * 1e6), m ? "$" + m + "M" : "None"]), String(tr.extra));
  $("#trSeason").addEventListener("change", (e) => { tr.year = +e.target.value; tr.outId = null; tr.auto = true; renderTrades(); });
  $("#trBudget").addEventListener("change", (e) => { tr.budget = +e.target.value; tr.outId = null; tr.auto = true; renderTrades(); });
  $("#trPos").addEventListener("change", (e) => { tr.pos = e.target.value; tr.outId = null; tr.auto = false; renderTrades(); });
  $("#trOut").addEventListener("change", (e) => { tr.outId = e.target.value; renderTrades(); });
  $("#trExtra").addEventListener("change", (e) => { tr.extra = +e.target.value; renderTrades(); });
  $("#trFree").addEventListener("change", (e) => { tr.free = e.target.value === "1"; renderTrades(); });
  function renderTrades() {
    const all = pool(tr.year);
    const ro = optimise(all, tr.budget, (p) => p.pred);
    if (ro && tr.auto) { // open on the swap with the biggest projected gain for the money available
      const ids = new Set(ro.picks.map((p) => p.id));
      let bestGain = -Infinity, pick = ro.picks[0];
      for (const o of ro.picks) {
        const avail = tr.extra + (tr.free ? o.salary : 0);
        for (const c of all) if (c.pos === o.pos && !ids.has(c.id) && c.salary <= avail + 1e-6 && c.pred - o.pred > bestGain) { bestGain = c.pred - o.pred; pick = o; }
      }
      tr.pos = pick.pos; tr.outId = pick.id; tr.auto = false; $("#trPos").value = tr.pos;
    }
    if (!ro) { $("#trCands").innerHTML = "<tbody><tr><td class='empty'>No roster fits this payroll.</td></tr></tbody>"; $("#trRoster").innerHTML = ""; return; }
    const atPos = ro.picks.filter((p) => p.pos === tr.pos).sort((a, b) => a.pred - b.pred);
    if (!tr.outId || !atPos.some((p) => p.id === tr.outId)) tr.outId = atPos[0].id;
    fillSelect($("#trOut"), atPos.map((p) => [p.id, p.name + " (" + money(p.salary) + ")"]), tr.outId);
    const out = atPos.find((p) => p.id === tr.outId);
    const onRoster = new Set(ro.picks.map((p) => p.id));
    const freed = tr.free ? out.salary : 0;
    const available = tr.extra + freed;
    const teamPred = ro.value, teamLo = ro.picks.reduce((s, p) => s + p.lo, 0);
    $("#trNote").textContent = "Starting roster: the best " + tr.year + " roster for " + money(tr.budget) + " (" + money(ro.cost) + " used), projected " + fmt1(teamPred) +
      " Runs Created. Replacing " + out.name + " (" + fmt1(out.pred) + " projected, " + money(out.salary) + "): up to " + money(available) + " can go to the new player" +
      (tr.free ? " (his salary is freed plus the extra money)." : " (his salary is still owed, so only the extra money is available).");
    const cands = all.filter((c) => c.pos === tr.pos && !onRoster.has(c.id) && c.salary <= available + 1e-6)
      .map((c) => ({ c, d: c.pred - out.pred, dlo: c.lo - out.lo, net: c.salary - freed, da: c.actual != null && out.actual != null ? c.actual - out.actual : null }))
      .filter((x) => x.d > 0).sort((a, b) => b.d - a.d).slice(0, 12);
    $("#trCands").innerHTML = cands.length
      ? tableHTML([["Player"], ["Salary", 1], ["Projected", 1], ["80% range", 1], ["Team RC change", 1], ["Team floor change", 1], ["Net payroll change", 1], ["RC per extra $1M", 1], ["What happened", 1]],
        cands.map(({ c, d, dlo, net, da }) => ["<span class='plink' data-player='" + esc(c.id + "|" + c.year) + "'>" + esc(c.name) + "</span>", money(c.salary), fmt1(c.pred), fmt1(c.lo) + "–" + fmt1(c.hi),
          "<span class='up'>" + signed(d) + "</span> → " + fmt1(teamPred + d), signed(dlo), (net >= 0 ? "+" : "−") + money(Math.abs(net)),
          net > 0 ? (d / (net / 1e6)).toFixed(1) : "free", da == null ? "–" : "<span class='" + (da >= 0 ? "up" : "down") + "'>" + signed(da) + "</span>"]))
      : "<tbody><tr><td class='empty'>No affordable player at " + tr.pos + " projects better than " + esc(out.name) + ". Add money or free his salary.</td></tr></tbody>";
    const rr = ro.picks.slice().sort((a, b) => (a.var_per_m ?? 1e9) - (b.var_per_m ?? 1e9));
    $("#trRoster").innerHTML = tableHTML([["Pos"], ["Player"], ["Salary", 1], ["Projected", 1], ["Above replacement", 1], ["Value per $1M", 1], [""]],
      rr.map((p, i) => ["<span class='pos'>" + p.pos + "</span>", "<span class='plink' data-player='" + esc(p.id + "|" + p.year) + "'>" + esc(p.name) + "</span>", money(p.salary), fmt1(p.pred), signed(p.var),
        p.var_per_m == null ? "–" : p.var_per_m.toFixed(1), i < 2 ? "<span class='chip'>trade candidate</span>" : ""]));
    void teamLo;
  }
  MB.render.trades = renderTrades;

  // ---------------- History ----------------
  const H = D.history;
  const PICKERS = [["pred", PRIMARY, "var(--s1)"], ["boost", "Boosting", "var(--s2)"], ["marcel", "Marcel", "var(--s3)"], ["trad", "Traditional stats", "var(--s4)"]];
  const hi = { year: null, budget: 40e6, pick: "pred" };
  const chartCache = {};
  if (!H) { $("#hiMissing").hidden = false; $("#hiBody").hidden = true; }
  else {
    const years = [...new Set(H.map((p) => p.year))].sort();
    hi.year = years[years.length - 1];
    seasonOpts($("#hiSeason"), years, hi.year);
    budgetOpts($("#hiBudget"), hi.budget);
    $("#hiPick").innerHTML = PICKERS.map(([k, label]) => '<button type="button" data-v="' + k + '" aria-pressed="' + (k === hi.pick) + '">' + label + "</button>").join("");
    $("#hiPick").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      hi.pick = b.dataset.v; $("#hiPick").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b)); renderHistory();
    }));
    $("#hiSeason").addEventListener("change", (e) => { hi.year = +e.target.value; renderHistory(); });
    $("#hiBudget").addEventListener("change", (e) => { hi.budget = +e.target.value; renderHistory(); });
  }
  const hpool = (year) => H.filter((p) => p.year === year && p.salary != null && p.actual != null);
  function histTable(picks, col) {
    const known = new Set(players.map((p) => p.id + "|" + p.year));
    const html = tableHTML([["Pos"], ["Player"], ["Salary", 1], ["Predicted", 1], ["Actual", 1]],
      picks.slice().sort(byPos).map((p) => ["<span class='pos'>" + p.pos + "</span>", esc(p.name), money(p.salary), fmt1(p[col]), fmt1(p.actual)]));
    const keys = picks.slice().sort(byPos).map((p) => (known.has(p.id + "|" + p.year) ? p.id + "|" + p.year : ""));
    let i = 0;
    return html.replace(/<tr>(?=<td>)/g, () => { const k = keys[i++]; return k ? "<tr data-player='" + esc(k) + "'>" : "<tr>"; });
  }
  function renderHistory() {
    if (!H) return;
    const ps = hpool(hi.year);
    const label = PICKERS.find((x) => x[0] === hi.pick)[1];
    const ro = optimise(ps, hi.budget, (p) => p[hi.pick]);
    const best = optimise(ps, hi.budget, (p) => p.actual);
    if (!ro || !best) { $("#hiTiles").innerHTML = tile("No roster fits", "–", "Try a larger budget"); return; }
    const act = ro.picks.reduce((s, p) => s + p.actual, 0);
    $("#hiTiles").innerHTML = [
      tile("Predicted at the time", fmt1(ro.value), label + " projections, " + money(ro.cost) + " of " + money(hi.budget)),
      tile("What it actually produced", fmt1(act), signed(act - ro.value) + " vs prediction", act >= ro.value ? "up" : "down"),
      tile("Hindsight best", fmt1(best.value), money(best.cost) + " used"),
      tile("Share of the hindsight best", (100 * act / best.value).toFixed(0) + "%", "of the runs a perfect pick would have bought"),
    ].join("");
    $("#hiRoster").innerHTML = histTable(ro.picks, hi.pick);
    $("#hiBest").innerHTML = histTable(best.picks, hi.pick);
    renderHistoryChart(ps);
  }
  function renderHistoryChart(ps) {
    const key = hi.year;
    const box = $("#hiChart");
    if (!chartCache[key]) {
      box.innerHTML = '<p class="empty">Building every roster for ' + key + "…</p>";
      const budgets = BUDGETS.filter((b, i) => i % 2 === 0);
      const series = PICKERS.map(([k]) => ({ k, pts: [] })).concat([{ k: "actual", pts: [] }]);
      let i = 0;
      const step = () => {
        const t0 = performance.now();
        while (i < budgets.length && performance.now() - t0 < 40) {
          const b = budgets[i];
          for (const s of series) {
            const r = optimise(ps, b, (p) => p[s.k]);
            s.pts.push(r ? [b, r.picks.reduce((a, p) => a + p.actual, 0)] : null);
          }
          i++;
        }
        if (i < budgets.length) setTimeout(step, 0);
        else { chartCache[key] = series; if (hi.year === key && MB.current() === "history") drawHistoryChart(series); }
      };
      setTimeout(step, 0);
      return;
    }
    drawHistoryChart(chartCache[key]);
  }
  function drawHistoryChart(series) {
    const names = Object.fromEntries(PICKERS.map(([k, l, c]) => [k, [l, c]]).concat([["actual", ["Hindsight best", "var(--ink-2)"]]]));
    $("#hiLegend").innerHTML = series.map((s) => '<span style="--c: ' + names[s.k][1] + '">' + names[s.k][0] + "</span>").join("");
    const box = $("#hiChart"); box.innerHTML = "";
    const W = Math.max(box.clientWidth, 320), Ht = 300, m = { l: 48, r: 110, t: 12, b: 40 };
    const pts = series.flatMap((s) => s.pts.filter(Boolean));
    const bmin = Math.min(...pts.map((p) => p[0])), bmax = Math.max(...pts.map((p) => p[0]));
    const lo = Math.floor(Math.min(...pts.map((p) => p[1])) / 100) * 100, top = Math.ceil(Math.max(...pts.map((p) => p[1])) / 100) * 100;
    const x = (b) => m.l + ((b - bmin) / (bmax - bmin)) * (W - m.l - m.r), y = (v) => Ht - m.b - ((v - lo) / (top - lo)) * (Ht - m.t - m.b);
    const svg = el("svg", { viewBox: `0 0 ${W} ${Ht}`, role: "img", "aria-label": "Actual Runs Created by budget, " + hi.year }, box);
    niceTicks(lo, top, 5).forEach((t) => { el("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: "var(--grid)" }, svg); txt(t, { x: m.l - 8, y: y(t) + 4, "text-anchor": "end" }, svg); });
    niceTicks(bmin / 1e6, bmax / 1e6, 6).forEach((t) => txt("$" + t + "M", { x: x(t * 1e6), y: Ht - m.b + 18, "text-anchor": "middle" }, svg));
    txt("Salary budget", { x: (m.l + W - m.r) / 2, y: Ht - 4, "text-anchor": "middle", class: "lbl" }, svg);
    if (hi.budget >= bmin && hi.budget <= bmax) el("line", { x1: x(hi.budget), x2: x(hi.budget), y1: m.t, y2: Ht - m.b, stroke: "var(--axis)" }, svg);
    const ends = series.map((s) => { const last = s.pts.filter(Boolean).pop(); return { k: s.k, y: y(last[1]) }; });
    const ord = ends.slice().sort((a, b) => a.y - b.y);
    for (let i = 1; i < ord.length; i++) if (ord[i].y - ord[i - 1].y < 15) ord[i].y = ord[i - 1].y + 15;
    series.forEach((s) => {
      const p = s.pts.filter(Boolean).map((q) => [x(q[0]), y(q[1])]);
      el("path", { d: "M" + p.map((q) => q.join(",")).join("L"), fill: "none", stroke: names[s.k][1], "stroke-width": 2, "stroke-linejoin": "round",
        "stroke-dasharray": s.k === "actual" ? "6 4" : "none" }, svg);
      txt(names[s.k][0], { x: p[p.length - 1][0] + 8, y: ends.find((e) => e.k === s.k).y + 4, class: "lbl" }, svg);
    });
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: Ht - m.t - m.b, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (e) => {
      const rect = svg.getBoundingClientRect(), px = ((e.clientX - rect.left) / rect.width) * W;
      const s0 = series[0].pts.filter(Boolean);
      let bi = 0; s0.forEach((q, i) => { if (Math.abs(x(q[0]) - px) < Math.abs(x(s0[bi][0]) - px)) bi = i; });
      const b = s0[bi][0];
      showTip(e, money(b) + " budget, " + hi.year, series.map((s) => { const q = s.pts.find((z) => z && z[0] === b); return [names[s.k][0], q ? q[1].toFixed(1) : "–"]; }));
    });
    hit.addEventListener("mouseleave", hideTip);
    const means = series.map((s) => { const v = s.pts.filter(Boolean).map((q) => q[1]); return [s.k, v.reduce((a, b) => a + b, 0) / v.length]; });
    const bestMean = means.find(([k]) => k === "actual")[1];
    $("#hiChartNote").textContent = "Actual Runs Created of each method's roster at every budget from $5M to $100M, " + hi.year + ". Across these budgets: " +
      means.filter(([k]) => k !== "actual").map(([k, v]) => names[k][0] + " " + (100 * v / bestMean).toFixed(0) + "%").join(", ") + " of the hindsight best.";
  }
  MB.render.history = renderHistory;

  if (MB.render[MB.current()]) MB.refresh();
})();
