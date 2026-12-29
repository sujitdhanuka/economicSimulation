"use strict";
const $ = id => document.getElementById(id);
const SETUP = JSON.parse($("setup").textContent);
const GROUPS = [
  ["Growth and people", ["gdp_real", "gdp_per_head", "population", "workers", "unemployment", "fertility", "life_expectancy"]],
  ["Spending, % of GDP", ["household_consumption", "fixed_investment", "government_consumption"]],
  ["Trade, % of GDP", ["exports", "imports", "current_account"]],
  ["Sectors", ["agriculture", "industry", "services", "agriculture_jobs"]],
  ["Government, banks and prices", ["government_balance", "government_debt", "private_credit", "broad_money", "inflation", "lending_rate"]],
  ["Foreign debt, economic model only", ["default_risk", "debt_payments"]],
];
const MAIN = ["gdp_real", "gdp_per_head", "population", "unemployment", "inflation", "government_debt", "workers"];  // the first six that a country has are shown first
const DEBT_MAIN = ["gdp_real", "default_risk", "unemployment", "debt_payments", "government_debt", "current_account"];  // after a change to foreign debt
const QUARTER_MAIN = ["growth_year", "inflation", "unemployment", "fixed_investment", "exports", "current_account"];
const VIEWS = ["forecast", "whatif", "accuracy", "latest", "details"];
const LINES = { actual: ["What really happened", "--actual"], sim: ["Simulated, average", "--simulated"], forecast: ["Forecast, average", "--forecast"], normal: ["Forecast without the change", "--ink-2"], imf: ["IMF outlook", "--ink"] };
const QUARTER_GROUPS = [
  ["Growth, prices and jobs", ["growth_year", "inflation", "unemployment", "lending_rate"]],
  ["Spending, % of GDP", ["household_consumption", "fixed_investment", "government_consumption"]],
  ["Trade, % of GDP", ["exports", "imports", "current_account"]],
];
for (const m of [...SETUP.models, ...SETUP.quarterly]) LINES[m.name] = [m.label, `--${m.name}`];
const DASHES = { economic: "7 3", boosted: "2 3", neural: "9 3 2 3", similar: "4 3", linear: "9 3 2 3", steady: "4 3", normal: "6 4", imf: "1 4" };
const GROUP_NOTES = {
  "Short-term policy": "Moves growth and jobs for a few years, then fades. Extra spending stays and adds to debt; the interest rate returns to normal.",
  "Long-term growth": "Builds up and lasts.",
  "The rest of the world": "Dearer oil only raises output in countries with large resource income.",
  "Who spends and who owes": "In this model, these don't change growth.",
  "Debt trouble": "Only for countries with figures on their foreign debt. The loss after a default was tested on 119 past defaults. Nervous lenders ask even more as payments grow, and stop lending when a default looks likely.",
  "Trade events": "Sanctions follow published studies. We found no effect of past trade agreements on growth, so they only change trade.",
  "Corruption and infrastructure": "Lost investment builds nothing. A sale pays off debt now, but the profits then go abroad.",
  "Limits to growth": "Small shortages cost little, large ones much more. Better technology makes up for part of them.",
};
const SHOWN_RUNS = 3;
const GUESS = ["estimated", "assumed"];

const state = { when: {}, mode: "year", quarterInfo: null, info: null, result: null, latest: null, view: "forecast", all: false, edits: { past: {}, latest: {} }, job: 0 };

// ---------- helpers
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in node ? node[k] = v : node.setAttribute(k, v);
  node.append(...children.filter(c => c !== null && c !== undefined));
  return node;
}
function svg(tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}
function number(x, digits) {
  if (x === null || x === undefined) return "–";
  const size = Math.abs(x);
  const d = digits ?? (size >= 1000 ? 0 : size >= 10 ? 1 : 2);
  return (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toLocaleString("en-US", { minimumFractionDigits: digits === undefined ? 0 : d, maximumFractionDigits: d });
}
const compact = x => Math.abs(x) >= 10000 ? x.toLocaleString("en-US", { notation: "compact", maximumFractionDigits: 1 }) : number(x);
const percent = x => x === null ? "–" : `${number(x, 1)}%`;
const signed = x => `${x > 0 ? "+" : ""}${number(x, 1)}%`;
const quarterly = n => n.startsWith("q:") ? state.latest.quarterly.find(q => `q:${q.name}` === n) : null;
const byQuarter = () => state.mode === "quarter";
const allGroups = () => state.result.quarterly ? QUARTER_GROUPS.map(([h, names]) => [h, names.filter(n => n in state.result.series)]).filter(g => g[1].length) : GROUPS.map(([h, names]) => [h, names.filter(shown)]).filter(g => g[1].length);
const shown = n => { const s = state.result.series[n]; return s !== undefined && (state.result.quarterly || !past() || s.sim !== undefined); };  // unemployment has no simulated past
const groups = () => state.all ? allGroups() : [["Main results", (state.result.quarterly ? QUARTER_MAIN : state.view === "whatif" && state.result.debt_events ? DEBT_MAIN : MAIN).filter(shown).slice(0, 6)]];
const past = () => state.view === "accuracy";  // the simulated past, or else the forecast
const side = () => past() ? "past" : "latest";  // which starting values are shown
const title = n => state.result?.quarterly ? { label: state.result.labels[n].label, unit: `${state.result.labels[n].unit}, by quarter` } : quarterly(n) ? { label: quarterly(n).label, unit: `${quarterly(n).unit}, by quarter` } : n === "gdp_real" ? { label: "Real GDP", unit: `${state.result.start} = 100` } : SETUP.results[n];
const tidy = x => x === null ? "" : String(Number(x.toPrecision(5)));

function showError(text) { $("error").textContent = text || ""; $("error").hidden = !text; if (text) $("error").scrollIntoView({ block: "nearest" }); }

async function call(url, body) {
  let reply;
  try {
    reply = await fetch(url, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
  } catch {
    throw new Error("The simulator isn't answering. Is it still running in the terminal?");
  }
  const data = await reply.json().catch(() => ({ error: "The simulator sent an answer that can't be read" }));
  if (!reply.ok) throw new Error(data.error || "Something went wrong");
  return data;
}

// ---------- starting values
function field(item, edits, info) {
  const changed = item.name in edits;
  const guess = GUESS.includes(item.quality) ? ` · ${item.quality}` : "";
  const label = el("label", { htmlFor: `v-${item.name}`, title: `${item.quality}${item.note ? ": " + item.note : ""}` }, item.label, el("small", {}, item.unit + guess));
  if (info) return el("div", { className: "field" }, label, el("output", { id: `v-${item.name}` }, item.value === null ? "no data" : compact(item.value)));
  const input = el("input", { type: "number", step: "any", id: `v-${item.name}`, value: changed ? edits[item.name] : tidy(item.value), placeholder: "no data" });
  const row = el("div", { className: "field" + (changed ? " changed" : "") }, label, input);
  input.addEventListener("input", () => {
    const typed = input.value.trim();
    if (typed === "" || typed === tidy(item.value)) delete edits[item.name]; else edits[item.name] = Number(typed);
    row.classList.toggle("changed", item.name in edits);
    stale();
  });
  input.addEventListener("change", () => { if (input.value.trim() === "") input.value = tidy(item.value); });
  return row;
}

function drawInputs() {
  const { info } = state, tab = side();
  if (!info) return;
  const items = info[tab], edits = state.edits[tab], open = [...$("inputs").querySelectorAll("details")].map(d => d.open);
  $("inputs-title").textContent = `Starting values, ${tab === "past" ? info.start : info.begin}`;
  $("inputs-help").textContent = tab === "past" ? `The simulated past starts from these ${info.start} values and is told nothing later. Changes only affect the economic model directly; the other models get the same effect.` : `The forecast starts from these ${info.begin} values${info.begin > info.last ? ", partly IMF estimates," : ""} and is told nothing later.`;
  const block = (group, summary, readOnly) => {
    const box = el("details", {}, el("summary", {}, summary));
    let last = "";
    for (const item of items.filter(i => i.group === group)) {
      if (item.block !== last) box.append(el("h4", {}, last = item.block));
      box.append(field(item, edits, readOnly));
    }
    return box;
  };
  $("inputs").replaceChildren(...items.filter(i => i.group === "main").map(i => field(i, edits, false)),
    block("advanced", "Advanced", false), block("info", "Other data, not used by the simulation", true));
  $("inputs").querySelectorAll("details").forEach((d, i) => { d.open = open[i] || false; });
}

function stale() { state.stale = true; $("status").textContent = "Values changed. Press Run to update."; drawEffect(); }

// ---------- what if
function setUpChanges() {
  let group = "", box;
  for (const c of SETUP.changes) {
    if (c.group !== group) {
      box = el("details", { open: group === "" }, el("summary", {}, group = c.group, el("b", { className: "count" })), el("p", { className: "muted" }, GROUP_NOTES[group]));
      $("changes").append(box);
    }
    const input = el("input", { type: "number", step: "any", id: `c-${c.name}`, value: 0, min: c.low, max: c.high });
    input.addEventListener("keydown", e => { if (e.key === "Enter") run(); });
    input.addEventListener("input", () => { $("preset").value = ""; $("preset-text").textContent = ""; markChanges(); stale(); });
    const from = el("select", { id: `from-${c.name}`, "aria-label": `${c.label}: first year` }), to = el("select", { id: `to-${c.name}`, "aria-label": `${c.label}: last year` });
    for (const s of [from, to]) s.addEventListener("change", () => { $("preset").value = ""; $("preset-text").textContent = ""; drawYears(); stale(); });
    box.append(el("div", { className: "field" }, el("label", { htmlFor: `c-${c.name}` }, c.label, el("small", {}, `${c.unit}, ${c.low} to ${c.high}${c.tested ? ". Tested" : ""}`)), input,
      el("div", { className: "years", id: `years-${c.name}`, hidden: true }, c.once ? "In" : "From", from, el("span", { hidden: c.once }, "to ", to))));
  }
  for (const name of Object.keys(SETUP.presets)) $("preset").append(el("option", { value: name }, (name === "deficit" ? "Borrow and spend" : name.replaceAll("-", " ")).replace(/^./, x => x.toUpperCase())));
  $("preset").addEventListener("change", () => {
    const preset = SETUP.presets[$("preset").value];
    for (const c of SETUP.changes) {
      const [first, last] = preset?.when[c.name] ?? usualYears(c.name), fits = first <= Number($("years").value);
      $(`c-${c.name}`).value = preset && fits ? preset.values[c.name] : 0;
      state.when[c.name] = [first, last];
    }
    drawYears(true);
    $("preset-text").textContent = preset ? preset.text : "";
    markChanges();
    run();
  });
}
function markChanges() {
  for (const c of SETUP.changes) {
    const on = Number($(`c-${c.name}`).value) !== 0;
    $(`c-${c.name}`).parentElement.classList.toggle("changed", on);
    $(`years-${c.name}`).hidden = !on;
  }
  $("changes").querySelectorAll("details").forEach(d => {
    const count = d.querySelectorAll(".changed").length;
    d.querySelector(".count").textContent = count ? `${count} changed` : "";
    if (count) d.open = true;
  });
}

// the years in which each change is on, counted from the year the forecast starts from. The last can be null: to the end
function drawYears(keep = false) {
  const begin = state.info?.begin, ahead = Math.min(Math.max(Math.round(Number($("years").value)) || SETUP.years, 1), SETUP.years);
  if (!begin) return;
  for (const c of SETUP.changes) {
    const from = $(`from-${c.name}`), to = $(`to-${c.name}`), old = state.when[c.name] ?? usualYears(c.name);
    let first = keep || !from.value ? old[0] : Number(from.value), last = keep || !to.value ? old[1] : to.value === "end" ? null : Number(to.value);
    first = Math.min(first, ahead);
    if (last !== null) last = last >= ahead ? null : Math.max(last, first);
    state.when[c.name] = [first, last];
    const all = Array.from({ length: ahead }, (_, i) => i + 1);
    from.replaceChildren(...all.map(i => el("option", { value: i }, begin + i)));
    from.value = first;
    to.replaceChildren(...all.filter(i => i >= first && i < ahead).map(i => el("option", { value: i }, begin + i)), el("option", { value: "end" }, "the end"));
    to.value = last ?? "end";
  }
}
// a world slump lasts two years unless other years are chosen. Everything else lasts to the end
const usualYears = name => name === "world" ? [1, 2] : [1, null];
function when() {
  const begin = state.info.begin, once = Object.fromEntries(SETUP.changes.map(c => [c.name, c.once]));
  return Object.fromEntries(Object.keys(scenario()).map(n => [n, state.when[n] ?? usualYears(n)]).filter(([n, [first, last]]) => n === "world" || first > 1 || (last !== null && !once[n])).map(([n, [first, last]]) => [n, [begin + first, last === null || once[n] ? null : begin + last]]));
}
function scenario() { return Object.fromEntries(SETUP.changes.map(c => [c.name, Number($(`c-${c.name}`).value)]).filter(([, x]) => x !== 0)); }

// ---------- running
const run = () => byQuarter() ? runQuarters() : runYears();

async function runQuarters() {
  const job = ++state.job, code = $("country").value;
  showError("");
  $("run").disabled = true;
  $("results").classList.add("busy");
  $("status").textContent = "Simulating…";
  $("loading").textContent = `Simulating ${$("country").selectedOptions[0].text}. This takes a few seconds, or up to half a minute for years that were not used before.`;
  $("loading").hidden = !$("results").hidden;
  const slow = setTimeout(() => { if (job === state.job) $("status").textContent = "Still working. A new quarter takes up to half a minute the first time…"; }, 6000);
  try {
    if (!chosen().length) throw new Error("Choose at least one model");
    if (!state.quarterInfo || state.quarterInfo.code !== code) {
      const info = await call(`/api/quarters/inputs?country=${encodeURIComponent(code)}`);
      if (job !== state.job) return;
      state.quarterInfo = info;
      const all = info.quarters, before = $("q-start").value;
      options($("q-start"), all.slice(0, -1), all.slice(0, -1).includes(before) ? before : all[Math.max(all.length - 13, 0)]);
      options($("q-begin"), all, all[all.length - 1]);
    }
    const all = state.quarterInfo.quarters, from = all.slice(all.indexOf($("q-start").value));
    options($("q-begin"), from, from.includes($("q-begin").value) ? $("q-begin").value : from[0]);
    const result = await call("/api/quarters/run", { country: code, start: $("q-start").value, begin: $("q-begin").value, quarters: Number($("q-count").value), models: chosen() });
    if (job !== state.job) return;
    state.result = result;
    draw();
    $("status").textContent = "";
  } catch (error) {
    if (job !== state.job) return;
    showError(error.message);
    $("status").textContent = "";
    if (!state.result?.quarterly || state.result.code !== code) $("results").hidden = true;  // don't leave another country's results on the page
  } finally {
    clearTimeout(slow);
    if (job === state.job) { $("run").disabled = false; $("loading").hidden = true; $("results").classList.remove("busy"); }
  }
}

function options(select, values, value, label = v => v) {
  select.replaceChildren(...[...values].reverse().map(v => el("option", { value: v }, label(v))));
  select.value = value;
}

async function runYears() {
  const job = ++state.job, code = $("country").value, wanted = Number($("start").value), base = Number($("begin").value) || null;
  let train = Number($("train").value), moved = "";
  state.stale = false;
  showError("");
  $("run").disabled = true;
  $("results").classList.add("busy");
  $("status").textContent = "Simulating…";
  $("loading").textContent = `Simulating ${$("country").selectedOptions[0].text}. This takes a few seconds, or up to half a minute for years that were not used before.`;
  $("loading").hidden = !$("results").hidden;
  const slow = setTimeout(() => { if (job === state.job) $("status").textContent = "Still working. New training years take up to half a minute the first time…"; }, 6000);
  try {
    if (!Number.isInteger(wanted)) throw new Error("The training years must be whole numbers");
    if (!chosen().length) throw new Error("Choose at least one model");
    if (!state.info || state.info.code !== code || state.info.start !== wanted || state.info.begin !== base) {
      // a forecast from the newest data stays that way in another country
      const newest = !state.info || base === state.info.last || base === null, estimate = state.info && base > state.info.last;
      const info = await call(`/api/inputs?country=${encodeURIComponent(code)}&start=${wanted}${newest ? "" : `&begin=${base}`}`);
      if (job !== state.job) return;
      if (!state.info || state.info.code !== info.code) state.edits = { past: {}, latest: {} };
      else {
        if (state.info.start !== info.start) state.edits.past = {};
        if (state.info.begin !== info.begin) state.edits.latest = {};
      }
      state.info = info;
      $("start").value = info.start; $("start").min = info.first; $("start").max = info.last - 1;
      options($("begin"), info.begins, info.begin, y => y > info.last ? `${y}, IMF estimate` : y);
      if (base !== null && !newest && info.begin !== base) moved = estimate ? `There are no newer IMF estimates for ${info.name}, so the forecast starts from ${info.begin}.` : `The forecast can't start from ${base} here, so ${info.begin} was used.`;
      drawInputs();
    }
    drawYears(true);
    if (!(train <= state.info.start - SETUP.shortest)) {
      train = SETUP.first;
      moved = `The models need at least ${SETUP.shortest} training years, so they were trained from ${train}.`;
      $("train").value = train;
    }
    const result = await call("/api/run", { country: code, train, start: state.info.start, years: Number($("years").value), runs: Number($("count").value), models: chosen(), guided: $("guided").checked, begin: state.info.begin, past_edits: state.edits.past, latest_edits: state.edits.latest, scenario: scenario(), when: when(), doubt: Number($("doubt").value) });
    if (job !== state.job) return;
    if (!state.latest || state.latest.code !== result.code) {
      const latest = await call(`/api/latest?country=${encodeURIComponent(code)}`);
      if (job !== state.job) return;
      state.latest = latest;
    }
    state.result = result;
    draw();
    $("status").textContent = state.info.start !== wanted ? `${result.name} can be simulated from ${state.info.first} to ${state.info.last - 1}, so ${state.info.start} was used.` : moved;
    if (state.stale) stale();  // something was changed during the run
  } catch (error) {
    if (job !== state.job) return;
    showError(error.message);
    $("status").textContent = state.result ? "The results below are from the previous run." : "";
    if (state.result?.quarterly) $("results").hidden = true;
  } finally {
    clearTimeout(slow);
    if (job === state.job) { $("run").disabled = false; $("loading").hidden = true; $("results").classList.remove("busy"); }
  }
}

// ---------- results
const chosen = () => (byQuarter() ? SETUP.quarterly : SETUP.models).filter(m => $(`${byQuarter() ? "q" : "m"}-${m.name}`).checked).map(m => m.name);
const separate = () => $("show-models").checked && state.result.models.length > 1;

function draw() {
  $("tip").hidden = true;
  $("results").hidden = false;
  if (state.result.quarterly) { short.hidden = true; drawHeadline(); drawQuarterTiles(); drawLegend(); drawCharts(); drawQuarterTables(); drawQuarterNotes(); return; }
  drawHeadline(); drawEffect(); drawTiles(); drawShort(); drawLegend(); drawCharts(); drawLatest(); drawTables(); drawNotes();
}

const tile = (label, value, note) => el("div", { className: "tile" }, el("span", {}, label), el("b", {}, value), el("span", {}, note));

const chance = x => x < 1 ? "under 1% chance" : x > 99 ? "over 99% chance" : `${Math.round(x)}% chance`;

// the main result in one or two sentences
function drawHeadline() {
  const r = state.result, between = (low, high) => low === null ? "" : `, probably between ${percent(low)} and ${percent(high)}`;
  const names = r.models.map(m => LINES[m][0].toLowerCase()), list = names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]} (average)` : names[0];
  const range = "“Probably” means that in past simulations reality was inside such a range 80% of the time.";
  if (r.quarterly) {
    const s = r.series.growth_year ?? r.series.inflation, what = r.series.growth_year ? "growth" : "inflation", i = r.at.end;
    const real = s?.actual[i] ?? null;
    $("headline").textContent = !s || s.forecast[i] === null ? `Quarterly forecast for ${r.name}, from ${r.begin} to ${r.end}.`
      : real !== null ? `Seen from ${r.begin}, ${what} in ${r.name} was likely to be about ${percent(s.forecast[i])} in ${r.end}${between(s.low[i], s.high[i])}. It really was ${percent(real)}.`
      : `${r.name}: ${what} is likely to be about ${percent(s.forecast[i])} in ${r.end}, compared with a year earlier${between(s.low[i], s.high[i])}.`;
    $("basis").textContent = `Models: ${list}. ${range}`;
    return;
  }
  const s = r.summary, verb = s.forecast < 0 ? "shrink" : "grow", range2 = s.forecast < 0 && s.low !== null ? `, with growth probably between ${percent(s.low)} and ${percent(s.high)}` : between(s.low, s.high), rate = percent(Math.abs(s.forecast));
  $("headline").textContent = (s.forecast_actual !== null ? `Seen from ${r.begin}, the economy of ${r.name} was likely to ${verb} about ${rate} a year to ${r.end}${range2}. It really ${s.forecast_actual < 0 ? "shrank" : "grew"} ${percent(Math.abs(s.forecast_actual))}.`
    : `${r.name}: the economy is likely to ${verb} about ${rate} a year to ${r.end}${range2}.`) + (r.changed ? ` This includes your “what if” change; without it, growth is ${percent(s.normal)}.` : "");
  $("basis").textContent = `Models: ${list}. ${range}`;
}

// what a change does, always in view on the "What if" tab
function drawEffect() {
  const r = state.result;
  $("update").hidden = !state.stale;
  if (!r || r.quarterly) { $("effect-text").textContent = ""; return; }
  const s = r.summary, range = s.low === null ? "" : ` (80% range ${percent(s.low)} to ${percent(s.high)})`, edited = r.edited.latest ? ` It starts from ${r.edited.latest} changed starting value${r.edited.latest > 1 ? "s" : ""}.` : "";
  $("effect-text").replaceChildren(...(state.stale ? ["Values changed. Update to see the effect."]
    : r.policy ? [...policyText(r, edited), ...warning(r)]
    : r.changed ? [el("b", {}, `${signed(s.gdp_change)} GDP in ${r.end}`), ` Growth of ${percent(s.forecast)} a year instead of ${percent(s.normal)}${range}.${edited}`, ...warning(r)]
    : [el("b", {}, "No change yet"), ` Growth of ${percent(s.forecast)} a year to ${r.end}${range}.${edited} Pick a ready-made change or type your own.`]));
}

// the risk of default where it matters, and what isn't tested
function warning(r) {
  const risk = r.debt_events && r.risk ? ` Risk of default in ${r.end}: ${number(r.risk.later, 0)}% (${r.risk.later_level}), instead of ${number(r.series.default_risk.normal[r.at.end], 0)}%.` : "";
  const c = r.chances, sizes = c.change_low === undefined ? "" : ` Allowing for doubt about the size: ${signed(c.change_low)} to ${signed(c.change_high)} GDP in ${r.end}.`;
  return [sizes, risk, r.assumed.length ? ` The size of this effect is an assumption: ${r.assumed.map(x => x[0].toLowerCase() + x.slice(1)).join("; ")}.` : ""];
}

// the largest short-term effect, and when it is over
function policyText(r, edited) {
  const p = r.policy.effect, size = p.gdp.map(Math.abs), i = size.indexOf(Math.max(...size)), points = x => `${x > 0 ? "+" : ""}${number(x, 1)}`;
  if (!size[i]) return [el("b", {}, "No effect in these years")];
  const gone = size.findIndex((x, j) => j > i && x <= size[i] / 4), normal = r.series.unemployment?.normal[r.at.begin + i + 1] ?? null;
  const rest = r.summary.gdp_change, jobs = `Unemployment ${points(p.unemployment[i])} points (likely ${points(p.unemployment_low[i])} to ${points(p.unemployment_high[i])})${normal === null ? "" : `, from ${percent(normal)}`}.`;
  return [el("b", {}, `${signed(p.gdp[i])} GDP in ${r.begin + i + 1}`), ` Likely between ${signed(p.gdp_low[i])} and ${signed(p.gdp_high[i])}. ${jobs} ${gone < 0 ? "" : `Mostly gone by ${r.begin + gone + 1}. `}With all your changes, GDP is ${signed(rest)} in ${r.end}.${edited}`];
}
function drawTiles() {
  const r = state.result, s = r.summary, average = r.models.length > 1 ? "average of the models" : LINES[r.models[0]][0].toLowerCase(), end = r.at.end;
  if (past()) {
    $("tiles").replaceChildren(
      tile(`Actual growth, ${r.start}–${r.last}`, percent(s.actual), "GDP, average per year"),
      tile(`Simulated growth, ${r.start}–${r.last}`, percent(s.sim), s.sim_low === null ? average : `80% range: ${percent(s.sim_low)} to ${percent(s.sim_high)}`),
      tile("Actual values inside the 80% range", s.inside === null ? "–" : `${Math.round(s.inside)}%`, `All results and years, ${r.start + 1}–${r.last}`));
    return;
  }
  const one = (n, label, show) => tile(`${label} in ${r.end}`, show(r.series[n].forecast[end]), `${show(r.series[n].forecast[r.at.begin])} in ${r.begin}` + (r.series[n].low[end] === null ? "" : `. 80% range: ${show(r.series[n].low[end])} to ${show(r.series[n].high[end])}`));
  $("tiles").replaceChildren(
    tile(`GDP growth per year, ${r.begin}–${r.end}`, percent(s.forecast), s.low === null ? "No range available" : `80% range: ${percent(s.low)} to ${percent(s.high)}`),
    one("gdp_per_head", "GDP per head", x => x === null ? "–" : `$${number(x, 0)}`),
    one("population", "Population", x => x === null ? "–" : x.toLocaleString("en-US", { notation: "compact", minimumFractionDigits: 2, maximumFractionDigits: 2 })),
    one("inflation", "Inflation", percent),
    ...(r.chances.smaller === undefined ? [] : [tile(`Economy smaller in ${r.end} than in ${r.begin}`, chance(r.chances.smaller), `At least one year of shrinking: ${chance(r.chances.shrinks)}`)]));
}

function key(name, band) {
  const color = `var(${LINES[name][1]})`;
  return el("i", { className: "key" + (band ? " band" : name === "normal" ? " dash" : ""), style: band ? `background:${color}` : `border-color:${color}` });
}

function dashed(name) {
  const box = svg("svg", { width: 22, height: 8, "aria-hidden": "true" });
  box.append(svg("line", { x1: 0, x2: 22, y1: 4, y2: 4, stroke: `var(${LINES[name][1]})`, "stroke-width": 2, "stroke-dasharray": DASHES[name] }));
  return box;
}

function drawLegend() {
  const r = state.result;
  const main = past() ? "sim" : "forecast", items = [["actual", LINES.actual[0]], past() ? ["sim", `Simulated from ${r.start}`] : ["forecast", `Forecast from ${r.begin}`]], extra = [];
  if (separate()) extra.push(...r.models.map(m => el("span", {}, dashed(m), LINES[m][0])));
  else {
    extra.push(el("span", {}, key(main, true), r.quarterly ? "80% range" : "80% of runs"));
    if ($("show-runs").checked) extra.push(el("span", {}, el("i", { className: "key thin", style: `border-color:var(${LINES[main][1]})` }), "Single runs"));
  }
  if (!past() && Object.values(r.series).some(s => s.imf)) extra.push(el("span", { title: `Published ${r.imf_date}` }, dashed("imf"), LINES.imf[0]));
  if (past()) extra.push(el("span", {}, el("i", { className: "key area" }), "Training years"));
  else if (marksOf(r).length) extra.push(el("span", {}, "▾ A change starts or ends"));
  $("legend").replaceChildren(...items.map(([n, text]) => el("span", {}, key(n), text)), ...extra,
    r.changed && !past() ? el("span", {}, key("normal"), LINES.normal[0]) : null || "");
}

function ticks(low, high, count) {
  const raw = (high - low) / count || 1, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(m => m * power).find(m => m >= raw * 0.999);
  const out = [];
  for (let i = Math.floor(low / step + 1e-9); i * step <= high + step * 0.999; i++) out.push(Number((i * step).toPrecision(12)));
  return out;
}

function linesOf(name) {
  const s = state.result.series[name], kind = past() ? "sim" : "forecast", lines = [];
  if (separate()) for (const m of state.result.models) if (s[`${kind}_${m}`]) lines.push([m, s[`${kind}_${m}`]]);
  lines.push(["actual", s.actual]);
  if (!past() && s.normal) lines.push(["normal", s.normal]);
  if (!past() && s.imf) lines.push(["imf", s.imf]);
  lines.push([kind, s[kind]]);
  return lines;
}

// shown when the models could have learned from more years
const short = el("p", { className: "muted", id: "short" }), allYears = el("button", { type: "button" }, `Train on all years since ${SETUP.first}`);
allYears.addEventListener("click", () => { $("train").value = SETUP.first; run(); });
$("short-place").append(short);

function drawShort() {
  const r = state.result, used = r.start - r.train, most = r.start - SETUP.first;
  short.hidden = used >= most || r.models.join() === "economic";
  const more = Math.round(r.summary.wider), effect = more > 0 ? `In past simulations such a short training made misses about ${more}% larger on average, so the simulation's 80% ranges are wider.` : "Longer training was usually at least as good in past simulations.";
  short.replaceChildren(`The learning models saw ${used} of the ${most} available years. ${effect} `, allYears);
}

// ---------- larger view of one chart
const large = el("dialog", { id: "large", "aria-labelledby": "large-title" });
document.body.append(large);
large.addEventListener("click", e => { if (e.target === large) large.close(); });  // a click outside the window
large.addEventListener("close", () => { $("tip").hidden = true; document.body.append($("tip")); large.replaceChildren(); });

function zoomIcon() {
  const icon = svg("svg", { viewBox: "0 0 20 20", width: 18, height: 18, fill: "none", stroke: "currentColor", "stroke-width": 1.7, "stroke-linecap": "round", "aria-hidden": "true" });
  icon.append(svg("circle", { cx: 8.5, cy: 8.5, r: 5.5 }), svg("path", { d: "M12.7 12.7 17 17M8.5 6v5M6 8.5h5" }));
  return icon;
}

function openLarge(name) {
  const t = title(name), box = svg("svg", { role: "img", tabindex: 0, "aria-label": `${t.label}, ${t.unit}. Use the arrow keys to read values.` });
  box.dataset.name = name;
  const close = el("button", { type: "button", className: "plain" }, "Close");
  close.addEventListener("click", () => large.close());
  const legend = quarterly(name) ? "" : $("legend").cloneNode(true);
  if (legend) legend.removeAttribute("id");
  large.replaceChildren(el("div", { className: "large-head" }, el("div", {}, el("h2", { id: "large-title" }, `${t.label}, ${state.result.name}`), el("small", {}, t.unit)), close), legend, box);
  if (!large.open) large.showModal();
  large.append($("tip"));  // only what is inside the window can be drawn above it
  chart(box);
}

function chartGrid(heading, names) {
  return el("section", {}, el("h3", {}, heading), el("div", { className: "grid" }, ...names.map(n => {
    const t = title(n), box = svg("svg", { role: "img", tabindex: 0, "aria-label": `${t.label}, ${t.unit}. Use the arrow keys to read values; the table below lists the main ones.` });
    box.dataset.name = n;
    const zoom = el("button", { type: "button", className: "zoom", title: "Larger view", "aria-label": `Larger view of ${t.label}` }, zoomIcon());
    zoom.addEventListener("click", () => openLarge(n));
    return el("div", { className: "chart" }, zoom, el("h4", {}, t.label), el("small", {}, t.unit), box);
  })));
}

function drawCharts() {
  const count = allGroups().flatMap(g => g[1]).length;
  $("show-all").textContent = state.all ? "Show only the main charts" : `Show all ${count} charts`;
  $("charts").classList.toggle("main", !state.all);
  $("show-all").setAttribute("aria-expanded", String(state.all));
  $("show-all").hidden = !state.all && groups()[0][1].length === count;
  $("charts").replaceChildren(...groups().map(([heading, names]) => chartGrid(heading, names)));
  $("charts").querySelectorAll("svg[data-name]").forEach(chart);
  if (!large.open) return;
  const name = large.querySelector("svg[data-name]").dataset.name;
  if (name.startsWith("q:") ? !quarterly(name) : !(name in state.result.series)) large.close(); else openLarge(name);
}

// the newest yearly and quarterly figures, which don't depend on the simulation
function drawLatest() {
  const l = state.latest, cell = x => x !== null && Math.abs(x) >= 1e6 ? x.toLocaleString("en-US", { notation: "compact", minimumFractionDigits: 2, maximumFractionDigits: 2 }) : number(x, x !== null && Math.abs(x) >= 1000 ? 0 : 1);
  const known = y => l.measured_until && y <= l.measured_until, bank = l.years[1];
  $("latest-text").textContent = !l.rows.length ? `The IMF publishes no outlook for ${l.name}.` : `IMF World Economic Outlook, published ${l.published}. ` + (l.measured_until ? `GDP was measured up to ${l.measured_until}; later years are estimates.` : "The IMF doesn't say which years were measured.") + " Some countries use fiscal years. The IMF's budget and debt cover all levels of government, unlike the central government figures in the simulator.";
  fill($("latest-table"), l.rows.length ? ["", ...l.years.map(y => known(y) ? `${y}` : `${y}, estimate`), `World Bank ${bank}`] : [], l.rows.map(r => [el("span", {}, r.label, el("small", {}, `, ${r.unit}`)), ...r.values.map(cell), cell(r.world_bank ?? null)]));
  const last = l.quarters[l.quarters.length - 1];
  $("quarters").replaceChildren(l.quarterly.length ? chartGrid(`By quarter, up to ${last}`, l.quarterly.map(q => `q:${q.name}`)) : el("p", { className: "muted" }, `The IMF has no quarterly figures for ${l.name}.`));
  $("quarters").querySelectorAll("svg[data-name]").forEach(chart);
}

// years with an event, and what happens in them
function marksOf(r) {
  return (r.events ?? []).flatMap(e => e.year ? [[e.first, e.label]] : [[e.first, `${e.label}: starts`], ...(e.last === null ? [] : [[e.last, `${e.label}: last year`]])]);
}

function chart(box) {
  const r = state.result, name = box.dataset.name, quarter = quarterly(name), s = quarter ? {} : r.series[name];
  // the simulated past ends with the last measured value
  const years = quarter ? state.latest.quarters : past() ? r.years.slice(0, r.at.last + 1) : r.years, cut = v => v.slice(0, years.length), at0 = quarter || !past() ? 0 : r.at.start;
  const lines = quarter ? [["actual", quarter.values]] : linesOf(name).map(([n, v]) => [n, cut(v)]);
  const bands = quarter || separate() ? [] : [past() ? ["sim", cut(s.sim_low), cut(s.sim_high), at0] : ["forecast", s.low, s.high, r.at.begin]];
  const runs = quarter || separate() || !$("show-runs").checked ? [] : Array.from({ length: SHOWN_RUNS }, (_, i) => past() ? ["sim", cut(s[`run${i + 1}`])] : ["forecast", s[`next${i + 1}`]]).filter(([, v]) => v);
  const W = Math.max(box.clientWidth, 200), H = box.clientHeight || 180, left = 46, right = 10, top = 14, bottom = 22;
  box.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const main = [...lines.flatMap(([, v]) => v), ...runs.flatMap(([, v]) => v)].filter(v => v !== null);
  const edges = bands.flatMap(b => [...b[1], ...b[2]]).filter(v => v !== null), room = 1.5 * (Math.max(...main) - Math.min(...main));
  // a very wide range may be cut off, so that the lines stay readable
  const values = [...main, ...edges.map(v => Math.min(Math.max(v, Math.min(...main) - room), Math.max(...main) + room))];
  let low = Math.min(...values), high = Math.max(...values);
  if (low > 0 && low < 0.4 * high) low = 0;
  if (high - low < 1e-9) { low -= 1; high += 1; }
  const marks = ticks(low, high, H > 300 ? 8 : 4);
  low = marks[0]; high = marks[marks.length - 1];
  const x = i => left + i / (years.length - 1) * (W - left - right), y = v => H - bottom - (Math.min(Math.max(v, low), high) - low) / (high - low) * (H - top - bottom);
  const parts = [svg("rect", { x: x(0), y: top, width: x(at0) - x(0), height: H - bottom - top, fill: "var(--grid)", opacity: 0.45 })];
  parts.push(...marks.map(m => svg("line", { x1: left, x2: W - right, y1: y(m), y2: y(m), stroke: m === 0 ? "var(--axis)" : "var(--grid)" })));
  parts.push(...marks.map(m => svg("text", { x: left - 6, y: y(m) + 4, "text-anchor": "end" }, compact(m))));
  const span = years.length - 1, labelled = quarter || r.quarterly, each = labelled ? 4 : 1, step = [1, 2, 5, 10, 20].find(n => span / each / n <= W / 58) || 25;
  years.forEach((label, i) => { const year = labelled ? label.endsWith("Q1") ? Number(label.slice(0, 4)) : NaN : label; if (year % step === 0) parts.push(svg("text", { x: x(i), y: H - 6, "text-anchor": i < 1 ? "start" : i > span - 1 ? "end" : "middle" }, year)); });
  const now = quarter ? span : r.at.last;
  if (!quarter) parts.push(svg("line", { x1: x(now), x2: x(now), y1: top, y2: H - bottom, stroke: "var(--axis)" }));
  for (const [n, lower, upper, begin] of bands) {
    const band = years.map((_, i) => i).filter(i => lower[i] !== null && upper[i] !== null);
    if (!band.length) continue;
    const from = s[n][begin] === null ? [] : [`${x(begin)},${y(s[n][begin])}`];
    parts.push(svg("polygon", { points: [...from, ...band.map(i => `${x(i)},${y(upper[i])}`), ...band.reverse().map(i => `${x(i)},${y(lower[i])}`)].join(" "), fill: `var(${LINES[n][1]})`, opacity: 0.15 }));
  }
  for (const [n, v, thin] of [...runs.map(l => [...l, true]), ...lines]) {
    let path = "", pen = false;
    v.forEach((value, i) => { if (value === null) { pen = false; return; } path += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(value).toFixed(1)}`; pen = true; });
    const look = { d: path, fill: "none", stroke: `var(${LINES[n][1]})`, "stroke-width": thin ? 1 : DASHES[n] ? 1.5 : 2, opacity: thin ? 0.55 : 1, "stroke-linejoin": "round", "stroke-linecap": "round" };
    if (DASHES[n]) look["stroke-dasharray"] = DASHES[n];
    parts.push(svg("path", look));
  }
  // when changes start and stop
  if (!quarter && !past()) for (const [year] of marksOf(r)) {
    const i = r.years.indexOf(year);
    if (i >= 0) parts.push(svg("line", { x1: x(i), x2: x(i), y1: top, y2: H - bottom, stroke: "var(--ink-2)", "stroke-dasharray": "2 3", opacity: 0.7 }), svg("path", { d: `M${x(i) - 4},${top - 6}h8l-4,6z`, fill: "var(--ink-2)" }));
  }
  const cross = svg("line", { y1: top, y2: H - bottom, stroke: "var(--ink-2)", visibility: "hidden" }), dots = svg("g", {});
  box.replaceChildren(...parts, cross, dots);

  let at = now;
  const show = (i, px, py) => {
    at = i;
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    const here = lines.filter(([, v]) => v[i] !== null);
    dots.replaceChildren(...here.map(([n, v]) => svg("circle", { cx: x(i), cy: y(v[i]), r: 4, fill: `var(${LINES[n][1]})`, stroke: "var(--surface)", "stroke-width": 2 })));
    const tip = $("tip"), rows = here.map(([n, v]) => el("div", {}, n === "imf" ? dashed(n) : key(n), el("b", {}, number(v[i])), el("span", {}, quarter ? "Measured" : (n === "sim" || n === "forecast") && r.models.length === 1 ? LINES[n][0].replace(", average", "") : LINES[n][0])));
    for (const [n, lower, upper] of bands) if (lower[i] !== null) rows.push(el("div", {}, key(n, true), el("b", {}, `${number(lower[i])} to ${number(upper[i])}`), el("span", {}, "80% range")));
    if (!quarter && !past()) for (const [year, text] of marksOf(r)) if (year === years[i]) rows.push(el("div", {}, el("span", {}, `▾ ${text}`)));
    tip.replaceChildren(el("strong", {}, String(years[i])), ...(rows.length ? rows : [el("div", {}, "No data")]));
    tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = `${px + 16 + w > innerWidth ? Math.max(px - w - 16, 4) : px + 16}px`;
    tip.style.top = `${Math.max(Math.min(py - h / 2, innerHeight - h - 4), 4)}px`;
  };
  const hide = () => { cross.setAttribute("visibility", "hidden"); dots.replaceChildren(); $("tip").hidden = true; };
  box.onpointermove = box.onpointerdown = e => {
    const area = box.getBoundingClientRect(), i = Math.round((e.clientX - area.left - left) / (W - left - right) * span);
    show(Math.min(Math.max(i, 0), span), e.clientX, e.clientY);
  };
  const beside = () => { const area = box.getBoundingClientRect(); show(at, area.left + x(at), area.top + H / 2); };
  box.onpointerleave = hide; box.onblur = hide;
  box.onfocus = () => { if (box.matches(":focus-visible")) beside(); };
  box.onkeydown = e => {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!move) return;
    e.preventDefault();
    at = Math.min(Math.max(at + move, 0), span);
    beside();
  };
}

function fill(table, head, rows) {
  table.replaceChildren(el("thead", {}, el("tr", {}, ...head.map(h => el("th", { scope: "col" }, h)))),
    el("tbody", {}, ...rows.map(row => el("tr", {}, ...row.map((c, i) => el(i ? "td" : "th", i ? {} : { scope: "row", style: "font-weight:400" }, c))))));
}

function drawTables() {
  const r = state.result, { start: at0, last: now, begin, end } = r.at, over = end <= now;
  const cell = x => x !== null && Math.abs(x) >= 1e6 ? x.toLocaleString("en-US", { notation: "compact", minimumFractionDigits: 2, maximumFractionDigits: 2 }) : number(x, x !== null && Math.abs(x) >= 1000 ? 0 : 1);
  const names = GROUPS.flatMap(g => g[1]).filter(n => n in r.series), many = r.models.length > 1, own = many ? r.models : [];
  const heads = own.map(m => LINES[m][0]), result = many ? "Average" : LINES[r.models[0]][0];
  const first = n => { const t = title(n); return el("span", {}, t.label, el("small", {}, `, ${t.unit}`)); };
  const range = (low, high) => low === null ? "–" : `${cell(low)} to ${cell(high)}`;
  $("table-text").textContent = `Simulated ${r.start}–${r.last}: values in ${r.last}. ` + (many ? "✓ marks the model closest to the actual value. " : "") + `“–” means that the sources have no measured ${r.last} value.`;
  fill($("table"), ["", `Actual ${r.start}`, `Actual ${r.last}`, ...heads, result, "80% range"], names.filter(n => r.series[n].sim).map(n => {
    const s = r.series[n], real = s.actual[now], values = own.map(m => s[`sim_${m}`][now]);
    const misses = values.map(v => real === null || v === null ? Infinity : Math.abs(v - real)), best = Math.min(...misses);
    return [first(n), cell(s.actual[at0]), cell(real), ...values.map((v, i) => misses[i] === best && best < Infinity ? el("b", {}, `✓ ${cell(v)}`) : cell(v)), cell(s.sim[now]), range(s.sim_low[now], s.sim_high[now])];
  }));
  $("table-next-text").textContent = `Forecast from ${r.begin}${r.begin > r.last ? ", using IMF estimates" : ""}: values in ${r.end}`;
  fill($("table-next"), ["", `Start ${r.begin}`, ...heads, result, "80% range", ...(over ? [`Actual ${r.end}`] : []), ...(r.changed ? ["Average without the change"] : [])], names.map(n => {
    const s = r.series[n];
    return [first(n), cell(s.forecast[begin]), ...own.map(m => cell(s[`forecast_${m}`]?.[end] ?? null)), cell(s.forecast[end]), range(s.low[end], s.high[end]), ...(over ? [cell(s.actual[end])] : []), ...(r.changed ? [cell(s.normal[end])] : [])];
  }));
  const label = { actual: "Actual", sim: "Economic model" };
  $("compared-text").textContent = `Simulated ${r.start}–${r.last}, after training on ${r.train}–${r.start}. Actual growth was ${percent(r.summary.actual)} a year` + (r.summary.trend === null ? "." : `, and simply continuing past growth gives ${percent(r.summary.trend)}.`);
  fill($("compared"), ["", "GDP growth per year", "Difference from actual, points", "Results closer than “nothing changes”", `Forecast growth to ${r.end}`],
    r.compared.map(c => [c.name === "average" ? "Average of these" : LINES[c.name][0], percent(c.growth), signed(c.growth - r.summary.actual).replace("%", ""), `${c.closer} of ${c.cases}`, percent(c.forecast)]));
  $("sources-text").textContent = `Percentage points per year, ${r.start}–${r.last}. Only the economic model can explain its growth.`;
  fill($("sources"), ["", ...r.sources.columns.map(c => label[c])], r.sources.rows.map(([n, ...v]) => [n[0].toUpperCase() + n.slice(1), ...v.map(x => number(x, 2))]));
  $("sheet-text").textContent = `Economic model, ${r.last}, % of GDP. Every line adds up to zero, because one side's debt is the other side's asset.`;
  fill($("sheet"), ["", ...r.sheet.columns], r.sheet.rows.map(([n, ...v]) => [n, ...v.map(x => number(x, 1))]));
}

function drawQuarterTiles() {
  if (past()) {
    const r = state.result, all = r.compared[r.compared.length - 1], points = x => x === undefined || x === null ? "–" : number(x, 1);
    $("tiles").replaceChildren(tile("GDP growth missed by", points(all.growth_year), `Points on average, ${r.start} to ${r.sim_end}`), tile("Inflation missed by", points(all.inflation), `Points on average, ${r.start} to ${r.sim_end}`),
      tile("Actual values inside the 80% range", r.inside === null ? "–" : `${Math.round(r.inside)}%`, `All results, from ${r.start} to ${r.sim_end}`));
    return;
  }
  const r = state.result, range = (s, low, high, i) => s[low][i] === null ? "No range available" : `80% range: ${percent(s[low][i])} to ${percent(s[high][i])}`, tiles = [];
  for (const [n, label] of [["growth_year", "GDP growth"], ["inflation", "Inflation"]]) {
    const s = r.series[n];
    if (!s) continue;
    const newest = s.actual.findLastIndex(x => x !== null);
    tiles.push(tile(`${label}, ${r.years[newest]}`, percent(s.actual[newest]), "Measured, from a year earlier"));
    if (s.forecast[r.at.end] !== null) tiles.push(tile(`${label}, forecast for ${r.end}`, percent(s.forecast[r.at.end]), range(s, "low", "high", r.at.end)));
  }
  $("tiles").replaceChildren(...tiles);
}

function drawQuarterTables() {
  const r = state.result, { start, begin, end, last, sim_end } = r.at, many = r.models.length > 1, own = many ? r.models : [], names = allGroups().flatMap(g => g[1]);
  const heads = own.map(m => LINES[m][0]), result = many ? "Average" : LINES[r.models[0]][0], cell = x => number(x, 1), range = (low, high) => low === null ? "–" : `${cell(low)} to ${cell(high)}`;
  const first = n => el("span", {}, r.labels[n].label, el("small", {}, `, ${r.labels[n].unit}`));
  $("table-text").textContent = `Simulated from ${r.start}: values in ${r.sim_end}. “–” means that there is no measured value.`;
  fill($("table"), ["", `Actual ${r.start}`, `Actual ${r.sim_end}`, ...heads, result, "80% range"], names.map(n => {
    const s = r.series[n];
    return [first(n), cell(s.actual[start]), cell(s.actual[sim_end]), ...own.map(m => cell(s[`sim_${m}`][sim_end])), cell(s.sim[sim_end]), range(s.sim_low[sim_end], s.sim_high[sim_end])];
  }));
  $("table-next-text").textContent = `Forecast from ${r.begin}: values in ${r.end}`;
  fill($("table-next"), ["", `Start ${r.begin}`, ...heads, result, "80% range", ...(end <= last ? [`Actual ${r.end}`] : [])], names.map(n => {
    const s = r.series[n];
    return [first(n), cell(s.forecast[begin]), ...own.map(m => cell(s[`forecast_${m}`]?.[end] ?? null)), cell(s.forecast[end]), range(s.low[end], s.high[end]), ...(end <= last ? [cell(s.actual[end])] : [])];
  }));
  $("compared-text").textContent = `Simulated from ${r.start} to ${r.sim_end}. Average distance from the actual values, over all quarters.`;
  fill($("compared"), ["", "GDP growth, points", "Inflation, points", "Results closer than “nothing changes”"], r.compared.map(c => [c.name === "average" ? "Average of these" : LINES[c.name][0], cell(c.growth_year ?? null), cell(c.inflation ?? null), `${c.closer} of ${c.cases}`]));
}

function drawQuarterNotes() {
  const r = state.result, notes = [], carried = Object.entries(r.carried);
  if (carried.length) notes.push(`Not published yet for ${r.begin}, so the forecast starts from an earlier quarter: ${carried.map(([n, q]) => `${r.labels[n].label} (${q})`).join(", ")}.`);
  if (r.missing.length) notes.push(`No quarterly figures for ${r.name}: ${r.missing.join(", ")}.`);
  if (r.sim_end !== r.last) notes.push(`The simulation covers at most ${SETUP.quarters.longest} quarters, so it ends in ${r.sim_end}.`);
  notes.push("The models learned from the quarterly figures of all countries, from 2010 up to the start of each simulation. They know nothing about events such as the pandemic, and use today's revised figures, not the first ones published.");
  notes.push("In past simulations, reality was inside the 80% range about 80% of the time. The average of the three models missed growth by 17 to 27% less than assuming that nothing changes, from a year ahead. For spending shares and lending rates the gain is small.");
  notes.push("A single run is one possible path: the average plus how reality departed from a past simulation of another country.");
  notes.push("Some values don't add up exactly, because each result is simulated on its own.");
  notes.push(`Source: IMF quarterly statistics, downloaded ${r.downloaded}. Quarters are calendar quarters.`);
  $("notes").replaceChildren(...notes.map(n => el("li", {}, n)));
}

const guesses = list => list.map(g => g.last ? `${g.label} (last measured ${g.last})` : g.label).join(", ");

function drawNotes() {
  const r = state.result, info = state.info, notes = [];
  if (r.guessed_past.length) notes.push(`No measured ${r.start} value, so the simulation starts from an estimate: ${guesses(r.guessed_past)}.`);
  if (r.guessed_latest.length) notes.push(`No measured ${r.begin} value, so the forecast starts from an estimate and is less certain than its range shows: ${guesses(r.guessed_latest)}. These figures are published later than GDP. “Forecast from” can start from an earlier year.`);
  for (const [year, list] of [[r.start, info.past_warnings], [r.begin, info.latest_warnings]]) notes.push(...list.map(w => `${year} data: ${w}.`));
  if (r.start < 1965) notes.push("Fertility and life expectancy stay the same in simulations from before 1965, because there are no earlier years to learn their usual change from.");
  if (r.edited.past) notes.push(`You changed ${r.edited.past} of the ${r.start} values, so the simulation no longer describes what the real country started from.`);
  if (r.edited.latest) notes.push(`You changed ${r.edited.latest} of the ${r.begin} values used by the forecast.`);
  if (r.begin < r.last) notes.push(`The forecast starts from ${r.begin} and is told nothing later, so you can compare it with what really happened up to ${r.last}.`);
  if (r.begin > r.last) notes.push(`The forecast starts from the IMF's ${r.begin} estimates for GDP, population, inflation, the current account and the exchange rate. The 80% range doesn't include doubts about them.`);
  if (Object.values(r.series).some(x => x.imf)) notes.push("The IMF outlook is shown for comparison and has no effect on the forecast, unless you start from its estimates.");
  if (r.changed) notes.push("The runs of a “what if” change also use larger and smaller effects: tested ones from their likely range, others as unsure as you chose. General uncertainty is much larger, so the 80% range hardly grows.");
  if (r.chances.smaller !== undefined) notes.push("The chances count the runs in which something happens. In 278 past forecasts, an economy that is smaller after ten years was given a 10% chance on average and came true in 10%. At least one year of shrinking was given 65% and came true in 73%, so that chance is somewhat too low.");
  if (r.risk) notes.push(`Risk that the government defaults on private lenders abroad within three years: ${number(r.risk.now, 0)}% in ${r.begin} (${r.risk.level}). It comes from debt payments, reserves and growth. In countries left out of the estimate, a high level (${r.risk.high}% or more) came before 52% of the defaults, and was a false alarm in 14% of the other years. It isn't meant for countries that are in default already. Later years are only right if the rest of the forecast is.`);
  if (r.weak_control) notes.push(`Control of corruption in ${r.name} is among the weakest third of countries. In that group, GDP fell below our 80% range 15% of the time, instead of 10%. So bad surprises are more likely here than the range shows.`);
  if (r.assumed.length) notes.push(`The size of these effects is an assumption, not tested on past cases: ${r.assumed.join("; ")}.`);
  if (r.policy) notes.push("The effects of spending, interest rates, a default and sanctions are the same size for every country. We tested the first three on past cases: budget cuts in 31 countries, interest rate surprises in 171, and 119 defaults in 74. The likely range also covers published studies. No reliable effect on inflation was found, so none is included; most studies find that higher rates lower it a little.");
  if (r.policy?.untested) notes.push(`${r.name} was not among the 31 countries in the spending test, so its effect is less certain.`);
  if (r.series.unemployment) notes.push("Unemployment is forecast to stay where it is, because that was closest to reality in past years. Only short-term policies move it.");
  if (r.summary.official_population && r.end > r.last) notes.push(`The World Bank projects a population of ${number(r.summary.official_population / 1e6, 1)} million in ${r.end}.`);
  notes.push("A single run is one possible path, with ups and downs copied from how reality departed from past simulations of other countries. Which years they fall in is random. The thick line is the models' own path and leaves such shocks out, so it is smoother than reality.");
  notes.push("In past simulations of 112 countries, reality was inside the 80% range about 80% of the time, up to 40 years ahead. Countries hit by wars or crises miss more often.");
  if (r.models.length > 1 || r.models[0] !== "economic") notes.push("The learning models know nothing about economics, so only spending, sectors and GDP per head are made to add up. The two tables on accounts use the economic model.");
  notes.push("The training years decide what the learning models see. The economic model always uses all earlier years for its rules.");
  notes.push(`Largest imbalance in the economic model's accounts: ${r.imbalance.toFixed(6)}% of GDP.`);
  notes.push(`Data downloaded ${info.downloaded}. Sources: World Bank, Penn World Table 11.0, Our World in Data, IMF (downloaded ${state.latest.downloaded}).`);
  $("notes").replaceChildren(...notes.map(n => el("li", {}, n)));
}

function download() {
  const r = state.result;
  if (!r) return;
  const names = Object.keys(r.series), kinds = [...new Set([...names.flatMap(n => Object.keys(r.series[n]))])], quote = t => `"${String(t).replaceAll('"', '""')}"`;
  const rows = [["result", "unit", r.quarterly ? "quarter" : "year", ...kinds].join(",")];
  for (const n of names) r.years.forEach((year, i) => rows.push([quote(title(n).label), quote(title(n).unit), year, ...kinds.map(k => r.series[n][k]?.[i] ?? "")].join(",")));
  const link = el("a", { href: URL.createObjectURL(new Blob([rows.join("\n") + "\n"], { type: "text/csv" })), download: `${r.code}_${r.start}_${r.end}.csv`.replaceAll(" ", "") });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// ---------- tabs
function setView(view) {
  state.view = VIEWS.includes(view) ? view : "forecast";
  for (const v of VIEWS) {
    $(`tab-${v}`).setAttribute("aria-selected", String(v === state.view));
    $(`tab-${v}`).tabIndex = v === state.view ? 0 : -1;
  }
  document.body.dataset.view = state.view;
  document.querySelectorAll("[data-views]").forEach(n => { n.hidden = !n.dataset.views.split(" ").includes(state.view); });
  $("results").setAttribute("aria-labelledby", `tab-${state.view}`);
  history.replaceState(null, "", state.view === "forecast" ? location.pathname : `#${state.view}`);
  drawInputs();
  if (state.result && !$("results").hidden) draw();  // charts need to be visible to know their size
}

// ---------- start
const wantedView = location.hash.slice(1);
for (const c of SETUP.countries) $("country").append(el("option", { value: c.code }, c.name));
$("country").value = "IND";
setUpChanges();
let choosing;
for (const m of SETUP.models) {
  const input = el("input", { type: "checkbox", id: `m-${m.name}`, checked: m.on });
  input.addEventListener("change", () => { clearTimeout(choosing); choosing = setTimeout(run, 700); });  // time to tick several
  $("models").append(el("label", { className: "model" }, input, el("span", {}, m.label, el("small", {}, m.text))));
}
for (const m of SETUP.quarterly) {
  const input = el("input", { type: "checkbox", id: `q-${m.name}`, checked: m.on });
  input.addEventListener("change", () => { clearTimeout(choosing); choosing = setTimeout(run, 700); });
  $("q-models").append(el("label", { className: "model" }, input, el("span", {}, m.label, el("small", {}, m.text))));
}
$("mode").value = "year";
$("mode").addEventListener("change", () => { document.body.dataset.mode = state.mode = $("mode").value;
  if (byQuarter() && ["whatif", "latest"].includes(state.view)) setView("forecast");
  run();
});
for (const id of ["begin", "q-start", "q-begin"]) $(id).addEventListener("change", run);
$("controls").addEventListener("submit", e => { e.preventDefault(); run(); });
$("country").addEventListener("change", run);
$("start").addEventListener("change", run);
$("train").addEventListener("change", run);
for (const id of ["count", "years", "q-count"]) $(id).addEventListener("input", stale);
$("doubt").addEventListener("change", stale);
for (const id of ["show-runs", "show-models"]) $(id).addEventListener("change", () => { if (state.result) draw(); });
$("show-all").addEventListener("click", () => { state.all = !state.all; drawCharts(); if (!state.all) $("charts").scrollIntoView({ block: "nearest" }); });
$("update").addEventListener("click", run);
$("to-details").addEventListener("click", () => setView("details"));
for (const v of VIEWS) $(`tab-${v}`).addEventListener("click", () => setView(v));
$("tabs").addEventListener("keydown", e => {
  const shown = VIEWS.filter(v => $(`tab-${v}`).offsetParent !== null), move = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (!move) return;
  e.preventDefault();
  setView(shown[(shown.indexOf(state.view) + move + shown.length) % shown.length]);
  $(`tab-${state.view}`).focus();
});
function advanced(open) {
  $("advanced").hidden = !open;
  $("advanced-button").setAttribute("aria-expanded", String(open));
  document.body.classList.toggle("advanced", open);
}
$("advanced-button").addEventListener("click", () => advanced($("advanced").hidden));
$("controls").addEventListener("invalid", () => advanced(true), true);  // so that the wrong value can be seen
// the tabs and the effect of a change stay below the header, whose height depends on the window
new ResizeObserver(() => document.documentElement.style.setProperty("--top", `${document.querySelector("header").offsetHeight}px`)).observe(document.querySelector("header"));
$("reset").addEventListener("click", () => { state.edits[side()] = {}; drawInputs(); run(); });
$("guided").addEventListener("change", run);
$("download").addEventListener("click", download);
let resizing;
addEventListener("resize", () => { clearTimeout(resizing); resizing = setTimeout(() => { if (state.result) document.querySelectorAll("svg[data-name]").forEach(chart); }, 150); });
setView(wantedView);
run();
