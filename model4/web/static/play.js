"use strict";
const $ = id => document.getElementById(id), SPACE = "http://www.w3.org/2000/svg", KEY = "beat-the-model";
let round = null, told = null, busy = false;

async function call(url, body = {}) {
  let reply;
  try { reply = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); }
  catch { throw new Error("The simulator isn't answering. Is it still running in the terminal?"); }
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(data.error || "Something went wrong");
  return data;
}
const percent = x => `${x < 0 ? "−" : ""}${Math.abs(x).toFixed(1)}%`;

function score() {
  try { const s = JSON.parse(localStorage.getItem(KEY)); if (s && [s.rounds, s.you, s.model, s.won].every(Number.isFinite)) return s; } catch { /* start again */ }
  return { rounds: 0, you: 0, model: 0, won: 0 };
}
function keep(s) { try { localStorage.setItem(KEY, JSON.stringify(s)); } catch { /* the score lasts until the page is closed */ } }
function drawScore() {
  const s = score();
  $("score").textContent = s.rounds ? `${s.rounds} ${s.rounds === 1 ? "round" : "rounds"}. You: ${Math.round(s.you / s.rounds)} points on average. The model: ${Math.round(s.model / s.rounds)}. You were closer ${s.won} ${s.won === 1 ? "time" : "times"}.` : "No rounds yet.";
}

function line(tag, attributes, text) {
  const node = document.createElementNS(SPACE, tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function draw() {
  const box = $("chart"), W = Math.max(box.clientWidth, 280), H = 300, left = 44, right = 12, top = 12, bottom = 24, guess = Number($("guess").value);
  box.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const past = round.history, count = past.length - 1, ahead = round.end - round.start, mine = Array.from({ length: ahead + 1 }, (_, i) => 100 * (1 + guess / 100) ** i);
  const lines = [["actual", past, 0], ["forecast", told ? told.guess : mine, count]];
  if (told) lines.push(["actual", told.real, count], ["simulated", told.model, count]);
  const all = lines.flatMap(l => l[1]).concat(told ? [...told.low, ...told.high] : [60, 180]), low = Math.min(...all, 100) * 0.97, high = Math.max(...all) * 1.03;
  const x = i => left + i / (count + ahead) * (W - left - right), y = v => H - bottom - (v - low) / (high - low) * (H - top - bottom);
  const raw = (high - low) / 5, power = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(m => m * power).find(m => m >= raw), parts = [];
  for (let v = Math.ceil(low / step) * step; v <= high; v += step) parts.push(line("line", { x1: left, x2: W - right, y1: y(v), y2: y(v), stroke: "var(--grid)" }), line("text", { x: left - 6, y: y(v) + 4, "text-anchor": "end" }, String(Math.round(v))));
  for (let i = 0; i <= count + ahead; i += 5) parts.push(line("text", { x: x(i), y: H - 6, "text-anchor": i ? i === count + ahead ? "end" : "middle" : "start" }, String(round.first + i)));
  parts.push(line("line", { x1: x(count), x2: x(count), y1: top, y2: H - bottom, stroke: "var(--axis)" }));
  if (told) parts.push(line("polygon", { points: [...told.high.map((v, i) => `${x(count + i)},${y(v)}`), ...told.low.map((v, i) => `${x(count + i)},${y(v)}`).reverse()].join(" "), fill: "var(--simulated)", opacity: 0.13 }));
  for (const [color, values, from] of lines) parts.push(line("path", { d: values.map((v, i) => `${i ? "L" : "M"}${x(from + i).toFixed(1)},${y(v).toFixed(1)}`).join(""), fill: "none", stroke: `var(--${color})`, "stroke-width": 2.5, "stroke-dasharray": color === "forecast" ? "6 4" : "none", "stroke-linejoin": "round" }));
  box.replaceChildren(...parts);
  $("legend").replaceChildren(...[["actual", "What really happened"], ["forecast", "Your guess"], ...(told ? [["simulated", "The model, with its 80% range"]] : [])].map(([color, text]) => {
    const item = document.createElement("span"), key = document.createElement("i");
    key.className = color === "forecast" ? "key dash" : "key";
    key.style.borderColor = `var(--${color})`;
    item.append(key, text);
    return item;
  }));
  $("guess-text").textContent = `${percent(guess)} a year`;
}

async function attempt(work) {
  if (busy) return;
  busy = true;
  $("error").hidden = true;
  $("answer").disabled = $("next").disabled = true;
  try { await work(); }
  catch (error) { $("error").textContent = error.message; $("error").hidden = false; }
  finally { busy = false; $("answer").disabled = $("next").disabled = false; $("answer").textContent = "Show what happened"; }
}

const start = () => attempt(async () => {
  round = await call("/api/play/new");
  told = null;
  $("asking").hidden = false; $("told").hidden = true;
  $("title").textContent = `A hidden country, ${round.first} to ${round.start}`;
  $("guess").value = Math.min(Math.max(round.recent, -8), 14);
  $("hint").textContent = `Growth was ${percent(round.past)} a year over the ${round.start - round.first} years shown, and ${percent(round.recent)} over the last five.`;
  $("clues").replaceChildren(...round.clues.flatMap(([name, value]) => { const a = document.createElement("dt"), b = document.createElement("dd"); a.textContent = name; b.textContent = value; return [a, b]; }));
  draw();
  call("/api/play/ready", { id: round.id }).catch(() => {});  // the model starts while the player thinks
});

$("answer").addEventListener("click", () => attempt(async () => {
  $("answer").textContent = "The model is thinking…";
  const guess = Number($("guess").value);
  told = await call("/api/play/guess", { id: round.id, guess });
  const g = told.growth, p = told.points, s = score(), mine = Math.abs(g.guess - g.real), its = Math.abs(g.model - g.real), won = mine < its;
  keep({ rounds: s.rounds + 1, you: s.you + p.guess, model: s.model + p.model, won: s.won + (won ? 1 : 0) });
  $("title").textContent = `${told.name}, ${round.first} to ${round.end}`;
  $("outcome").textContent = `It was ${told.name}. Its economy really grew ${percent(g.real)} a year. You said ${percent(g.guess)}: ${p.guess} points. The model said ${percent(g.model)}: ${p.model} points. ${won ? "You beat the model!" : mine === its ? "A draw." : "The model was closer this time."}`;
  $("asking").hidden = true; $("told").hidden = false;
  draw(); drawScore();
}));
$("next").addEventListener("click", start);
$("guess").addEventListener("input", draw);
$("again").addEventListener("click", () => { keep({ rounds: 0, you: 0, model: 0, won: 0 }); drawScore(); });
addEventListener("resize", () => { if (round) draw(); });
drawScore();
start();
