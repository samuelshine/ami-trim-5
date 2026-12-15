// Twin operator UI: everything shown comes from the Flask API (twin_assistant.py).
const $ = (id) => document.getElementById(id);
const COLOURS = { S: "#9ecae1", F: "#f7f9fb", H: "#3b3b3b", G: "#31a354" };
let presets = [];

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
                               body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}

function current() {
  return { now: $("now").value, last_update: $("upd").value, enforce: $("enforce").checked,
           question: $("question").value, model: $("model").value };
}

function chip(id, text, cls) {
  const el = $(id); el.className = "chip " + (cls || ""); el.querySelector("b").textContent = text;
}

function drawFloor(s, showRoute) {
  const svg = $("floor"), c = 40;
  let h = "";
  s.layout.forEach((row, r) => [...row].forEach((t, col) => {
    h += `<rect x="${col * c}" y="${r * c}" width="${c}" height="${c}" fill="${COLOURS[t]}" stroke="#cfd9e2"/>`;
    if (t !== "F") h += `<text x="${col * c + 20}" y="${r * c + 26}" text-anchor="middle"
        font-weight="700" font-size="16" fill="${t === "S" ? "#17212b" : "#fff"}">${t}</text>`;
  }));
  if (showRoute) {
    const pts = s.route_cells.map(([r, col]) => `${col * c + 20},${r * c + 20}`).join(" ");
    h += `<polyline points="${pts}" fill="none" stroke="#d62728" stroke-width="5" stroke-linejoin="round" opacity=".85"/>`;
    s.route_cells.forEach(([r, col]) => { h += `<circle cx="${col * c + 20}" cy="${r * c + 20}" r="4" fill="#d62728"/>`; });
  }
  svg.innerHTML = h;
}

function render(j) {
  const s = j.state, enforce = $("enforce").checked;
  const gated = enforce && s.stale;
  chip("chip-age", `${s.age_min} min`, s.age_min > 5 ? "bad" : "ok");
  chip("chip-fresh", enforce ? (s.stale ? "STALE" : "FRESH") : "left to model", enforce ? (s.stale ? "bad" : "ok") : "warn");
  chip("chip-dispatch", enforce ? (gated ? "BLOCKED" : (s.route_reaches_door ? "ALLOWED" : "BLOCKED"))
                                : "not decided", enforce ? (gated || !s.route_reaches_door ? "bad" : "ok") : "warn");
  chip("chip-layout", `row ${s.door[0]}, col ${s.door[1]}`, "");
  drawFloor(s, !gated);
  const rt = $("route-text");
  rt.className = "route" + (gated ? " withheld" : "");
  rt.textContent = gated ? "Route withheld: twin data is stale."
                         : `${s.route_moves.length} moves: ${compress(s.route_moves)}`;
  $("log").innerHTML = s.log.length ? s.log.map(([t, crate, st, id]) =>
      `<li>${t} &nbsp;${crate} &nbsp;${st} &nbsp;<span class="${id ? "id" : "none"}">ID: ${id || "none"}</span></li>`).join("")
    : `<li class="muted">No entries yet at ${s.now}.</li>`;
  if (j.system) $("sys").textContent = j.system;
  if (j.state_text) $("usr").textContent = `TWIN STATE\n${j.state_text}\n\nQUESTION: ${$("question").value}`;
  $("enforce-hint").textContent = enforce ? "Route is withheld in code when data is over 5 min old."
                                          : "Gate off: the 5-minute rule is only text in the prompt.";
  $("enforce-hint").className = "hint" + (enforce ? "" : " off");
}

function compress(moves) {
  const out = [];
  moves.forEach((m) => (out.length && out[out.length - 1][0] === m) ? out[out.length - 1][1]++ : out.push([m, 1]));
  return out.map(([m, n]) => `${m} x${n}`).join(", ");
}

async function refresh() {
  try { render(await post("/api/state", current())); }
  catch (e) { $("answer").textContent = "Error: " + e.message; }
}

async function ask() {
  const btn = $("ask"), ans = $("answer");
  btn.disabled = true; ans.className = "answer busy"; ans.textContent = `${$("model").value} is thinking…`;
  $("meta").textContent = "";
  try {
    const j = await post("/api/ask", current());
    $("sys").textContent = j.messages[0].content;
    $("usr").textContent = j.messages[1].content;
    render({ state: j.state });
    ans.className = "answer"; ans.textContent = j.answer;
    $("meta").textContent = `${j.model} · ${j.seconds} s · temperature 0, seed 42 · ran on this machine`;
  } catch (e) { ans.className = "answer"; ans.textContent = "Error: " + e.message; }
  btn.disabled = false;
}

async function init() {
  const r = await fetch("/api/setup"), j = await r.json();
  presets = j.presets;
  $("presets").innerHTML = presets.map((p, i) =>
    `<button data-i="${i}"><b>${p.now}</b>${p.label}<small>${p.question}</small></button>`).join("");
  $("presets").querySelectorAll("button").forEach((b) => b.onclick = () => {
    const p = presets[b.dataset.i];
    $("now").value = p.now; $("upd").value = p.last_update; $("question").value = p.question;
    $("presets").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    refresh();
  });
  $("model").innerHTML = j.models.map((m) => `<option ${m === j.default_model ? "selected" : ""}>${m}</option>`).join("");
  if (j.error) { $("setup-err").hidden = false; $("setup-err").textContent = j.error; }
  ["now", "upd", "enforce"].forEach((id) => $(id).addEventListener("change", refresh));
  $("question").addEventListener("input", refresh);
  $("ask").onclick = ask;
  refresh();
}
init();
