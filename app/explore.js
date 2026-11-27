/* Interactive layer: a shared player panel opened from anywhere, a global player search,
 * the model playground (the exact Ridge model running in the browser) and history playback.
 * Uses helpers the main page shares on window.MB.
 */
(function () {
  "use strict";
  const MB = window.MB;
  if (!MB || !MB.D) return;
  const { D, $, el, txt, esc, money, fmt1, players } = MB;
  const INS = D.insights, PG = D.playground;
  const keyOf = (p) => p.id + "|" + p.year;
  const byKey = Object.fromEntries(players.map((p) => [keyOf(p), p]));
  const signed = (d, nd = 1) => (d == null || isNaN(d) ? "–" : (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(nd));
  const tile = (label, value, hint, cls) => '<div class="tile"><div class="label">' + label + '</div><div class="value' + (cls ? " " + cls : "") + '">' + value + '</div><div class="hint">' + (hint || "") + "</div></div>";

  // ---------- readable feature names ----------
  const FEAT = { AVG: "Batting average", OBP: "On-base %", SLG: "Slugging %", OPS: "OPS", ISO: "Isolated power", BB_rate: "Walk rate",
    K_rate: "Strikeout rate", BABIP: "BABIP", SecA: "Secondary average", RC_per_PA: "Runs Created per PA", G: "Games", PA: "Plate appearances",
    HR: "Home runs", RBI: "RBI", R: "Runs", SB: "Stolen bases", RC: "Runs Created", age: "Age", seasons_seen: "Seasons of history",
    missed_to_date: "Seasons missed", games_missed: "Games not played" };
  function featLabel(f) {
    const m = f.match(/^(.*)_(lag1|avg3)$/);
    if (!m) return FEAT[f] || f;
    return (FEAT[m[1]] || m[1]) + (m[2] === "lag1" ? ", the season before" : ", 3-season avg");
  }

  // ---------- diverging contribution bars (shared by the panel and the playground) ----------
  function contribChart(box, items, opts) {
    box.innerHTML = "";
    if (!items.length) return;
    const W = Math.max(box.clientWidth, 280), rowH = 30, left = Math.min(200, W * 0.48), right = 52, H = items.length * rowH + 8;
    const maxAbs = Math.max(1, ...items.map((i) => Math.max(Math.abs(i.s), Math.abs(i.was ?? 0))));
    const zero = left + (W - left - right) / 2, sc = (W - left - right) / 2 / maxAbs;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label }, box);
    el("line", { x1: zero, x2: zero, y1: 0, y2: H, stroke: "var(--axis)" }, svg);
    items.forEach((it, i) => {
      const y = 4 + i * rowH + rowH / 2, w = Math.abs(it.s) * sc;
      txt(it.label, { x: 0, y: y + 4, class: "lbl" }, svg);
      el("rect", { x: it.s >= 0 ? zero : zero - w, y: y - 8, width: Math.max(w, 1), height: 16, rx: 3, fill: it.s >= 0 ? "var(--s1)" : "var(--neg)" }, svg);
      if (it.was != null && Math.abs(it.was - it.s) > 0.05) {
        const ww = Math.abs(it.was) * sc;
        el("rect", { x: it.was >= 0 ? zero : zero - ww, y: y - 8, width: Math.max(ww, 1), height: 16, rx: 3, fill: "none", stroke: "var(--muted)", "stroke-width": 1.5, "stroke-dasharray": "3 2" }, svg);
      }
      txt(signed(it.s), { x: it.s >= 0 ? zero + Math.max(w, Math.abs(it.was ?? 0) * sc) + 6 : zero - Math.max(w, Math.abs(it.was ?? 0) * sc) - 6, y: y + 4, "text-anchor": it.s >= 0 ? "start" : "end", class: "lbl" }, svg);
    });
  }

  // ---------- the shared player panel ----------
  const drawer = $("#drawer"), backdrop = $("#drawerBackdrop");
  let lastFocus = null;
  function closePanel() { drawer.hidden = true; backdrop.hidden = true; if (lastFocus) lastFocus.focus(); }
  $("#drClose").addEventListener("click", closePanel);
  backdrop.addEventListener("click", closePanel);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !drawer.hidden) closePanel(); });

  function openPlayer(id, year) {
    const p = byKey[id + "|" + year] || players.find((q) => q.id === id);
    if (!p) return;
    lastFocus = document.activeElement;
    const k = keyOf(p);
    $("#drName").textContent = p.name;
    $("#drMeta").textContent = p.pos + " · projecting " + p.year + " from " + (p.year - 1) + " and earlier · age " + (p.age == null ? "–" : p.age + 1) + " in " + p.year + " · " + money(p.salary);
    $("#drActions").innerHTML = (PG && PG.players[k] ? '<button type="button" class="theme" data-act="pg">Try it in the playground</button>' : "") +
      '<button type="button" class="theme" data-act="cmp">Add to Compare</button>';
    $("#drActions").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      closePanel();
      if (b.dataset.act === "pg") { pgLoad(k); location.hash = "playground"; }
      else { if (MB.compareAdd) MB.compareAdd(p.id, p.year); location.hash = "compare"; }
    }));
    const inRange = p.actual == null ? "" : p.actual < p.lo ? "below the range" : p.actual > p.hi ? "above the range" : "inside the range";
    $("#drTiles").innerHTML = [
      tile("Projected Runs Created", fmt1(p.pred), "80% range " + fmt1(p.lo) + "–" + fmt1(p.hi)),
      tile("Actual " + p.year, fmt1(p.actual), inRange),
      tile("Above replacement", p.var == null ? "–" : signed(p.var), p.repl == null ? "" : "replacement " + p.pos + " ≈ " + fmt1(p.repl)),
      tile("Marcel / traditional", fmt1(p.marcel) + " / " + fmt1(p.trad), "other projections"),
    ].join("");
    const ex = INS && INS.shap.players[k];
    drawer.hidden = false; backdrop.hidden = false;
    if (ex) {
      $("#drShapNote").textContent = "Starts at the projection for an average player (" + INS.shap.base.toFixed(1) + "); each feature moves it up or down, ending at " + fmt1(p.pred) + ".";
      contribChart($("#drShap"), ex.contributions.map((c) => ({ label: featLabel(c.f), s: c.s })).concat([{ label: "All other features", s: ex.other }]), { label: "Feature contributions" });
    } else { $("#drShapNote").textContent = "No explanation available."; $("#drShap").innerHTML = ""; }
    const sims = INS && INS.similar.players[k];
    $("#drSim").innerHTML = !sims ? "<tbody><tr><td class='empty'>No comparison available.</td></tr></tbody>" :
      "<thead><tr><th>Player</th><th class='num'>Season</th><th class='num'>Age</th><th class='num'>RC then</th><th class='num'>RC next</th></tr></thead><tbody>" +
      sims.map((c) => "<tr><td>" + esc(INS.names[c.id] || c.id) + "</td><td class='num'>" + c.season + "</td><td class='num'>" + c.age + "</td><td class='num'>" + c.rc.toFixed(1) + "</td><td class='num'>" + c.rc_next.toFixed(1) + "</td></tr>").join("") + "</tbody>";
    $("#drClose").focus();
  }
  MB.openPlayer = openPlayer;

  // Anything marked data-player="id|year" opens the panel: lineup rows, chart dots, table rows.
  document.addEventListener("click", (e) => {
    const t = e.target.closest && e.target.closest("[data-player]");
    if (!t || drawer.contains(t) || t.closest("#ptable")) return;
    const [id, yr] = t.getAttribute("data-player").split("|");
    openPlayer(id, +yr);
  });

  // ---------- type-ahead used by the global and playground searches ----------
  function suggest(input, box, pool, onPick) {
    let hits = [];
    const show = () => {
      const q = input.value.trim().toLowerCase();
      if (q.length < 2) { box.hidden = true; return; }
      hits = pool().filter((p) => p.name.toLowerCase().includes(q)).sort((a, b) => b.year - a.year || b.pred - a.pred).slice(0, 8);
      box.innerHTML = hits.length ? hits.map((p, i) => '<button type="button" data-i="' + i + '">' + esc(p.name) + ' <span class="muted">' + p.pos + " · " + p.year + " · " + fmt1(p.pred) + " RC</span></button>").join("")
        : '<div class="empty" style="padding:8px 10px">No match</div>';
      box.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { onPick(hits[+b.dataset.i]); input.value = ""; box.hidden = true; }));
      box.hidden = false;
    };
    input.addEventListener("input", show);
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && hits[0] && !box.hidden) { onPick(hits[0]); input.value = ""; box.hidden = true; }
      if (e.key === "ArrowDown") { const f = box.querySelector("button"); if (f) { e.preventDefault(); f.focus(); } }
      if (e.key === "Escape") box.hidden = true;
    });
    document.addEventListener("click", (e) => { if (!box.contains(e.target) && e.target !== input) box.hidden = true; });
  }
  suggest($("#globalSearch"), $("#globalSuggest"), () => players, (p) => openPlayer(p.id, p.year));
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !/input|textarea|select/i.test(document.activeElement.tagName)) { e.preventDefault(); $("#globalSearch").focus(); }
  });

  // ---------- model playground ----------
  const COUNTS = ["G", "AB", "R", "H", "2B", "3B", "HR", "RBI", "SB", "CS", "BB", "SO", "IBB", "HBP", "SH", "SF", "GIDP"];
  // Same formulas as moneyballml/features.py add_metrics (a division by zero gives 0).
  function metrics(r) {
    const div = (a, b) => (b ? a / b : 0);
    const singles = r.H - r["2B"] - r["3B"] - r.HR, tb = singles + 2 * r["2B"] + 3 * r["3B"] + 4 * r.HR;
    const PA = r.AB + r.BB + r.HBP + r.SH + r.SF, AVG = div(r.H, r.AB), SLG = div(tb, r.AB), RC = div((r.H + r.BB) * tb, r.AB + r.BB);
    const OBP = div(r.H + r.BB + r.HBP, r.AB + r.BB + r.HBP + r.SF);
    return { G: r.G, PA, HR: r.HR, RBI: r.RBI, R: r.R, SB: r.SB, RC, AVG, OBP, SLG, OPS: OBP + SLG, ISO: SLG - AVG,
      BB_rate: div(r.BB, PA), K_rate: div(r.SO, PA), BABIP: div(r.H - r.HR, r.AB - r.SO - r.HR + r.SF),
      SecA: div(tb - r.H + r.BB + r.SB - r.CS, r.AB), RC_per_PA: div(RC, PA) };
  }
  const SLIDERS = [
    ["G", "Games", 0, 162], ["AB", "At-bats", 50, 700], ["H", "Hits", 0, 260], ["2B", "Doubles", 0, 60], ["3B", "Triples", 0, 20],
    ["HR", "Home runs", 0, 60], ["BB", "Walks", 0, 150], ["SO", "Strikeouts", 0, 220], ["SB", "Stolen bases", 0, 70],
    ["R", "Runs", 0, 140], ["RBI", "RBI", 0, 150], ["age", "Age", 19, 42],
  ];
  const pg = { key: null, raw: null, age: null };
  const idx = PG ? Object.fromEntries(PG.features.map((f, i) => [f, i])) : {};

  function featuresFor(base, raw, age) {
    const x = base.x.slice(), cur = metrics(raw), orig = {};
    PG.features.forEach((f, i) => { orig[f] = base.x[i]; });
    for (const f of PG.features) {
      const i = idx[f];
      if (f in cur) x[i] = cur[f];
      else if (f.endsWith("_avg3")) { const b = f.slice(0, -5); x[i] = orig[f] + (cur[b] - orig[b]) / base.k; }
      else if (f === "age") x[i] = age;
      else if (f === "games_missed") x[i] = Math.max(0, 162 - raw.G);
    }
    return x;
  }
  function ridge(x) {
    const terms = x.map((v, i) => PG.coef[i] * (v - PG.mean[i]) / PG.scale[i]);
    return { pred: PG.intercept + terms.reduce((a, b) => a + b, 0), terms };
  }
  function pgLoad(k) {
    if (!PG || !PG.players[k]) return;
    pg.key = k; pg.raw = Object.assign({}, PG.players[k].raw); pg.age = PG.players[k].x[idx.age];
    pgSliders(); pgRender();
  }
  MB.playgroundLoad = pgLoad;
  function clampRaw(r) {
    r.H = Math.min(r.H, r.AB);
    const xbh = r["2B"] + r["3B"] + r.HR;
    if (xbh > r.H) r.H = Math.min(r.AB, xbh);
    if (r.H > r.AB) r.AB = r.H;
  }
  function pgSliders() {
    const base = PG.players[pg.key];
    $("#pgSlidersNote").textContent = "Season " + (byKey[pg.key].year - 1) + ". Hits can't exceed at-bats, and doubles + triples + home runs can't exceed hits; the sliders keep them consistent.";
    $("#pgSliders").innerHTML = SLIDERS.map(([k, label, lo, hi]) => {
      const v = k === "age" ? pg.age : pg.raw[k], was = k === "age" ? base.x[idx.age] : base.raw[k];
      return '<div class="pg-row" data-k="' + k + '"><label for="pg_' + k + '">' + label + '</label><input type="range" id="pg_' + k + '" min="' + lo + '" max="' + Math.max(hi, was) +
        '" step="1" value="' + v + '"><span class="v">' + v + '</span><span class="was">was ' + was + "</span></div>";
    }).join("");
    $("#pgSliders").querySelectorAll("input").forEach((inp) => inp.addEventListener("input", () => {
      const k = inp.closest(".pg-row").dataset.k, v = +inp.value;
      if (k === "age") pg.age = v; else { pg.raw[k] = v; clampRaw(pg.raw); }
      $("#pgSliders").querySelectorAll(".pg-row").forEach((row) => {
        const kk = row.dataset.k, val = kk === "age" ? pg.age : pg.raw[kk], was = kk === "age" ? base.x[idx.age] : base.raw[kk];
        row.querySelector("input").value = val; row.querySelector(".v").textContent = val;
        row.classList.toggle("changed", val !== was);
      });
      pgRender();
    }));
  }
  function pgRender() {
    const base = PG.players[pg.key], p = byKey[pg.key];
    const before = ridge(base.x), now = ridge(featuresFor(base, pg.raw, pg.age));
    const edited = SLIDERS.some(([k]) => (k === "age" ? pg.age !== base.x[idx.age] : pg.raw[k] !== base.raw[k]));
    $("#pgWho").textContent = p.name + " · " + p.pos + " · projecting " + p.year;
    const d = now.pred - before.pred, m = metrics(pg.raw);
    $("#pgTiles").innerHTML = [
      tile("Projected Runs Created, " + p.year, now.pred.toFixed(1), edited ? signed(d) + " from your edits" : "unedited: matches the dashboard", edited ? (d >= 0 ? "up" : "down") : ""),
      tile("Original projection", before.pred.toFixed(1), "80% range " + fmt1(p.lo) + "–" + fmt1(p.hi) + (edited ? " (not recomputed)" : "")),
      tile("Edited season line", m.AVG.toFixed(3).replace(/^0/, "") + " / " + m.OBP.toFixed(3).replace(/^0/, "") + " / " + m.SLG.toFixed(3).replace(/^0/, ""), "AVG / OBP / SLG, " + m.PA + " PA"),
      tile("What actually happened", fmt1(p.actual), p.year + " Runs Created"),
    ].join("");
    const order = now.terms.map((t, i) => i).sort((a, b) => Math.abs(now.terms[b]) + Math.abs(before.terms[b]) - Math.abs(now.terms[a]) - Math.abs(before.terms[a]));
    const top = order.slice(0, 10), rest = order.slice(10);
    const items = top.map((i) => ({ label: featLabel(PG.features[i]), s: now.terms[i], was: before.terms[i] }));
    items.push({ label: "All other features", s: rest.reduce((a, i) => a + now.terms[i], 0), was: rest.reduce((a, i) => a + before.terms[i], 0) });
    $("#pgShapNote").textContent = "Exact contributions: each feature's coefficient × its distance from the training average. They start from " + PG.intercept.toFixed(1) +
      " (an average player) and add up to " + now.pred.toFixed(1) + ". Ten largest shown." + (edited ? " The 80% range comes from boosted models that run only in Python, so it is not recomputed for edited stats." : "");
    contribChart($("#pgShap"), items, { label: "Projection explanation" });
  }
  $("#pgReset").addEventListener("click", () => pg.key && pgLoad(pg.key));
  suggest($("#pgSearch"), $("#pgSuggest"), () => players.filter((p) => PG && PG.players[keyOf(p)]), (p) => pgLoad(keyOf(p)));
  MB.render.playground = () => {
    if (!PG) { $("#pgWho").textContent = "Playground data is missing: rerun python -m moneyballml.export."; return; }
    if (!pg.key) {
      const start = players.filter((p) => p.year === Math.max(...players.map((q) => q.year)) && PG.players[keyOf(p)]).sort((a, b) => b.pred - a.pred)[0];
      pgLoad(keyOf(start));
    } else pgRender();
  };

  // ---------- history playback: step through 2011-2016 ----------
  const hiSeason = $("#hiSeason");
  if (hiSeason && D.history) {
    const btn = document.createElement("button");
    btn.type = "button"; btn.className = "theme play-btn"; btn.textContent = "Play 2011–2016"; btn.setAttribute("aria-pressed", "false");
    hiSeason.closest(".controls").appendChild(btn);
    let timer = null;
    const stop = () => { clearInterval(timer); timer = null; btn.textContent = "Play 2011–2016"; btn.setAttribute("aria-pressed", "false"); };
    btn.addEventListener("click", () => {
      if (timer) return stop();
      const opts = [...hiSeason.options].map((o) => o.value);
      let i = 0;
      const go = () => { hiSeason.value = opts[i]; hiSeason.dispatchEvent(new Event("change")); };
      btn.textContent = "Stop"; btn.setAttribute("aria-pressed", "true"); go();
      timer = setInterval(() => { if (++i >= opts.length || MB.current() !== "history") return stop(); go(); }, 3500);
    });
  }

  if (MB.render[MB.current()]) MB.refresh();
})();
