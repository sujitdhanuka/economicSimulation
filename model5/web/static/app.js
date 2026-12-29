"use strict";
const $ = id => document.getElementById(id), VIEWS = ["experiments", "game", "trust", "how"], KEY = "run-a-country";
let info = null, last = null, game = null;

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in node ? node[k] = v : node.setAttribute(k, v);
  node.append(...children);
  return node;
}
function svg(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}
const fixed = (x, digits = 1) => { const t = Math.abs(x).toFixed(digits); return (x < 0 && Number(t) ? "−" : "") + t; };
const signed = (x, digits = 1) => (Number(Math.abs(x).toFixed(digits)) && x > 0 ? "+" : "") + fixed(x, digits);

async function call(url, body) {
  let reply;
  try { reply = await fetch(url, body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); }
  catch { throw new Error("The model isn't answering. Is it still running in the terminal?"); }
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(data.error || "Something went wrong");
  return data;
}
async function attempt(button, status, text, work) {
  $("error").hidden = true;
  button.disabled = true;
  status.textContent = text;
  try { await work(); }
  catch (error) { $("error").textContent = error.message; $("error").hidden = false; }
  finally { button.disabled = false; status.textContent = ""; }
}

// lines: [{ values, color, name }], band: { low, high }
function chart(title, note, labels, lines, band, unit) {
  const W = 340, H = 190, left = 38, right = 10, top = 10, bottom = 22, picture = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title });
  const all = [...lines.flatMap(l => l.values), ...(band ? [...band.low, ...band.high, 0] : [])];
  let low = Math.min(...all), high = Math.max(...all);
  if (high - low < 1) { const middle = (high + low) / 2; low = middle - 0.5; high = middle + 0.5; }
  const room = (high - low) * 0.06; low -= room; high += room;
  const x = i => left + i / Math.max(labels.length - 1, 1) * (W - left - right), y = v => H - bottom - (v - low) / (high - low) * (H - top - bottom);
  const raw = (high - low) / 5, power = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(m => m * power).find(m => m >= raw);
  for (let v = Math.ceil(low / step) * step; v <= high; v += step)
    picture.append(svg("line", { x1: left, x2: W - right, y1: y(v), y2: y(v), stroke: Math.abs(v) < step / 100 && band ? "var(--axis)" : "var(--grid)" }), svg("text", { x: left - 5, y: y(v) + 4, "text-anchor": "end" }, fixed(v, step % 1 ? 1 : 0)));
  labels.forEach((l, i) => picture.append(svg("text", { x: x(i), y: H - 6, "text-anchor": "middle" }, String(l))));
  if (band) picture.append(svg("polygon", { points: [...band.high.map((v, i) => `${x(i)},${y(v)}`), ...band.low.map((v, i) => `${x(i)},${y(v)}`).reverse()].join(" "), fill: "var(--one)", opacity: 0.16 }));
  for (const l of lines) {
    picture.append(svg("path", { d: l.values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(""), fill: "none", stroke: `var(--${l.color})`, "stroke-width": 2, "stroke-linejoin": "round" }));
    if (l.values.length === 1) picture.append(svg("circle", { cx: x(0), cy: y(l.values[0]), r: 4, fill: `var(--${l.color})` }));
  }
  const mark = svg("line", { y1: top, y2: H - bottom, stroke: "var(--axis)", visibility: "hidden" }), read = el("div", { className: "read" });
  picture.append(mark);
  picture.addEventListener("pointermove", event => {
    const box = picture.getBoundingClientRect(), scale = Math.min(box.width / W, box.height / H), at = (event.clientX - box.left - (box.width - W * scale) / 2) / scale;
    const i = Math.min(Math.max(Math.round((at - left) / (W - left - right) * (labels.length - 1)), 0), labels.length - 1) || 0;
    mark.setAttribute("x1", x(i)); mark.setAttribute("x2", x(i)); mark.setAttribute("visibility", "visible");
    read.textContent = `Year ${labels[i]}: ` + lines.map(l => `${lines.length > 1 ? l.name + " " : ""}${(band ? signed : fixed)(l.values[i])}`).join(", ") + ` ${unit}` + (band ? ` (${signed(band.low[i])} to ${signed(band.high[i])})` : "");
  });
  picture.addEventListener("pointerleave", () => { mark.setAttribute("visibility", "hidden"); read.textContent = ""; });
  const legend = lines.length > 1 ? [el("div", { className: "legend" }, ...lines.map(l => el("span", {}, el("i", { className: `key ${l.color}` }), l.name)))] : [];
  return el("div", { className: "card" }, el("h2", { textContent: title }), el("div", { className: "read", textContent: note }), ...legend, picture, read);
}
function table(node, head, rows) {
  node.replaceChildren(el("thead", {}, el("tr", {}, ...head.map(h => el("th", { textContent: h })))), el("tbody", {}, ...rows.map(r => el("tr", {}, ...r.map(c => el("td", { textContent: c }))))));
}

// experiments
function chosen() { return info.changes.find(c => c.name === $("change").value); }
function pickChange() {
  const c = chosen();
  $("unit").textContent = `Size, ${c.unit}`;
  Object.assign($("size"), { min: c.low, max: c.high, value: c.usual, step: c.unit.startsWith("months") ? 1 : 0.5 });
  $("about").textContent = `From ${fixed(c.low, 0)} to ${fixed(c.high, 0)}. It begins in the second year. Each run is compared with a run that has the same luck but no change.`;
}
// the year with the largest average effect, and whether it is clear of chance
function strongest(r) {
  const e = r.effect, i = e.mean.reduce((best, v, k) => Math.abs(v) > Math.abs(e.mean[best]) ? k : best, 0);
  return { year: i + 1, mean: e.mean[i], clear: Math.abs(e.mean[i]) > 2.5 * e.error[i] };
}
function showExperiment(r) {
  const parts = ["gdp", "unemployment", "inflation"].map(n => {
    const x = r.results[n], s = strongest(x);
    return s.clear ? `${x.label}: ${signed(s.mean)}${n === "gdp" ? "%" : " points"} in year ${s.year}, where it differs most.` : `${x.label}: no clear effect.`;
  });
  const q = r.inequality;
  parts.push(Math.abs(q.mean) > 2.5 * q.error ? `Inequality of savings (Gini) at the end: ${signed(q.mean)} points.` : "Inequality of savings: no clear effect.");
  $("short").textContent = `Average of ${r.runs} pairs of runs. ${parts.join(" ")}`;
  $("charts").replaceChildren(...Object.values(r.results).map(x => chart(x.label, `Change compared with no change, ${x.unit}. Shaded: 80% of the runs`, r.years, [{ values: x.effect.middle, color: "one", name: x.label }], x.effect, x.unit)));
  table($("numbers"), ["Average change", ...r.years.map(y => `Year ${y}`)], Object.values(r.results).map(x => [`${x.label} (${x.unit})`, ...x.effect.mean.map(v => signed(v, 2))]));
  $("found").hidden = false;
}

// the game
function best() { try { const b = Number(localStorage.getItem(KEY)); return Number.isFinite(b) ? b : 0; } catch { return 0; } }
function showBest() { $("best").textContent = best() ? `Your best score in this browser: ${best()} of 100.` : "Scores stay in this browser."; }
function policy() { return Object.fromEntries(info.policies.map(p => [p.name, Number($(`policy-${p.name}`).value)])); }
function showCost() {
  const p = policy(), cost = p.spending + p.transfer - info.tax_worth * p.tax;
  for (const q of info.policies) $(`value-${q.name}`).textContent = `${signed(p[q.name])} ${q.unit}`;
  $("cost").textContent = `This year ${cost < 0 ? "adds" : "costs"} ${fixed(Math.abs(cost))}% of GDP. Left for all remaining years: ${fixed(game.room)}%.`;
  $("play").disabled = cost > game.room + 1e-9;
}
function showGame() {
  const g = game, event = g.events[g.events.length - 1];
  $("board").hidden = false;
  $("year").textContent = g.over ? "The eight years are over" : `${g.country}, year ${g.year + 1} of ${g.years}`;
  $("news").textContent = event ? `Last year: ${event}` : "";
  for (const id of ["policies", "cost", "play"]) $(id).hidden = g.over;
  if (g.score.total === null) {
    $("score").textContent = "Your score starts after the first year";
    $("parts").textContent = `Growth, jobs, steady prices, debt and equality all count. Normal here: growth ${fixed(g.normal.growth)}%, inflation ${fixed(g.normal.inflation)}%, unemployment ${fixed(g.normal.unemployment)}%.`;
  } else {
    $("score").textContent = `${g.over ? "Final score" : "Score so far"}: ${g.score.total} of 100. The twin without policies: ${g.twin_score.total}`;
    $("parts").textContent = `60 means that everything went as usual. Your parts: ${g.score.parts.map(([n, x]) => `${n} ${signed(x, 0)}`).join(", ")}.`;
  }
  const labels = g.mine.map((_, i) => i), of = (side, key) => side.map(y => y[key]);
  $("game-charts").replaceChildren(...[["growth", "GDP growth", "%"], ["unemployment", "Unemployment", "% of workers"], ["inflation", "Inflation", "%"], ["debt", "Government debt", "% of GDP"]].map(([k, title, unit]) =>
    chart(title, `${unit}. Year 0 is the year before you started`, labels, [{ values: of(g.mine, k), color: "one", name: "Yours" }, { values: of(g.twin, k), color: "two", name: "Twin" }], null, unit)));
  if (g.over && g.score.total > best()) { try { localStorage.setItem(KEY, g.score.total); } catch { /* not kept */ } }
  showBest();
  if (!g.over) showCost();
}
function drawPolicies() {
  $("policies").replaceChildren(...info.policies.map(p => el("div", { className: "policy" }, el("label", { htmlFor: `policy-${p.name}`, textContent: p.label }),
    el("input", { id: `policy-${p.name}`, type: "range", min: p.low, max: p.high, step: 0.5, value: 0, oninput: showCost }), el("output", { id: `value-${p.name}` }), el("small", { textContent: p.text }))));
}

// how far to trust it
function showTrust() {
  const facts = info.facts, test = info.forecast_test;
  if (facts) {
    $("facts-text").textContent = `${facts.filter(f => f.passed).length} of ${facts.length} checks passed, with limits that were fixed before the first run. The behaviour settings were then chosen to meet these checks, so this shows that the model can behave like real economies. It doesn't prove that it works for the same reasons.`;
    table($("facts"), ["Check", "Result", "Expected", ""], facts.map(f => [f.text, fixed(f.middle, 2), `${fixed(f.least)} to ${fixed(f.most)}`, f.passed ? "Passed" : "Failed"]));
  } else $("facts-text").textContent = "Not measured yet: python -m model5.facts";
  if (test) {
    const failed = Object.entries(test.tests).filter(([, t]) => !t.passed).map(([n]) => n), names = { gdp: "GDP growth, points a year", inflation: "Inflation, on a scale that dampens very high rates", unemployment: "Unemployment, points" };
    $("test-text").textContent = `It forecast 1 to 5 years ahead for ${test.countries} countries that were not used to choose anything, without knowing what came later. ` +
      (failed.length ? `Rule fixed beforehand: it is only used for forecasts if it makes them better in 90% of random draws of countries. It failed for: ${failed.join("; ")}.` : "It made the forecasts better by the rule fixed beforehand.") + " Below: how far off each forecast was on average.";
    table($("test"), ["Average miss", "This model", "Model 4", "Nothing changes"], Object.entries(test.results).map(([n, r]) => [names[n], fixed(r.abm, 2), n === "unemployment" ? "same as nothing changes" : fixed(r.model4, 2), fixed(r.same, 2)]));
  } else $("test-text").textContent = "Not measured yet: python -m model5.forecast_test";
}

function show(view) {
  for (const v of VIEWS) { $(v).hidden = v !== view; $(`tab-${v}`).setAttribute("aria-selected", v === view); $(`tab-${v}`).tabIndex = v === view ? 0 : -1; }
}
VIEWS.forEach((v, i) => {
  $(`tab-${v}`).addEventListener("click", () => show(v));
  $(`tab-${v}`).addEventListener("keydown", event => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (step) { const next = VIEWS[(i + step + VIEWS.length) % VIEWS.length]; show(next); $(`tab-${next}`).focus(); }
  });
});
$("change").addEventListener("change", pickChange);
$("run").addEventListener("click", () => attempt($("run"), $("status"), "Running. This takes up to a minute…", async () => {
  last = await call("/api/experiment", { change: $("change").value, size: Number($("size").value), runs: Number($("runs").value), country: $("country").value || null });
  showExperiment(last);
}));
$("new-game").addEventListener("click", () => attempt($("new-game"), $("game-status"), "Building the country…", async () => {
  game = await call("/api/game/new", { country: $("game-country").value });
  drawPolicies();
  showGame();
}));
$("play").addEventListener("click", async () => {
  await attempt($("play"), $("game-status"), "The year goes by…", async () => { game = await call("/api/game/play", { id: game.id, policy: policy() }); showGame(); });
  if (!game.over) showCost();
});
(async () => {
  show("experiments");
  try { info = await call("/api/info"); }
  catch (error) { $("error").textContent = error.message; $("error").hidden = false; return; }
  $("change").replaceChildren(...info.changes.map(c => el("option", { value: c.name, textContent: c.text })));
  for (const id of ["country", "game-country"]) $(id).append(...Object.entries(info.countries).map(([code, name]) => el("option", { value: code, textContent: name })));
  Object.assign($("runs"), { min: info.runs[0], max: info.runs[1] });
  pickChange(); showBest(); showTrust();
})();
