// Viva Examiner front end. Talks only to the local Flask server.
const $ = (s, el = document) => el.querySelector(s);
const state = { session: null, plan: [], q: 0, scores: {} };

const modelSel = $("#model");
const entries = $("#entries");

function model() { return modelSel.value; }

async function postJSON(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
                              body: JSON.stringify({ session: state.session, ...body }) });
  const data = await r.json();
  if (!r.ok || data.error) throw new Error(data.error || r.statusText);
  return data;
}

// Read a newline-delimited JSON stream of tokens from Flask.
async function stream(url, body, onToken) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
                              body: JSON.stringify({ session: state.session, ...body }) });
  if (!r.ok) throw new Error((await r.json()).error || r.statusText);
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const msg = JSON.parse(buf.slice(0, nl));
      buf = buf.slice(nl + 1);
      if (msg.error) throw new Error(msg.error);
      if (msg.token) onToken(msg.token);
    }
  }
}

function ticking(el, label) {
  const t0 = performance.now();
  el.classList.remove("error");
  el.textContent = `${label} 0.0 s`;
  const id = setInterval(() => { el.textContent = `${label} ${((performance.now() - t0) / 1000).toFixed(1)} s`; }, 100);
  return () => { clearInterval(id); return (performance.now() - t0) / 1000; };
}

// Show `code` spans from model text as code, everything else as plain text.
function withCode(el, text) {
  const esc = text.replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  el.innerHTML = esc.replace(/`([^`]+)`/g, "<code>$1</code>");
}

function showError(el, err) { el.textContent = err.message; el.classList.add("error"); }

// ------------------------------------------------------------ models
async function loadModels() {
  try {
    const r = await fetch("/api/models");
    const list = await r.json();
    if (list.error) throw new Error(list.error);
    modelSel.innerHTML = list.map(m =>
      `<option value="${m.name}">${m.name} · ${m.params}, ${m.size_gb} GB</option>`).join("");
    const saved = localStorage.getItem("model");
    if (saved && list.some(m => m.name === saved)) modelSel.value = saved;
    $("#nb-model").textContent = `Examiner: ${model()}`;
  } catch (e) {
    modelSel.innerHTML = "<option>Ollama is not reachable</option>";
    $("#model-note").textContent = e.message;
  }
}
modelSel.addEventListener("change", () => {
  localStorage.setItem("model", model());
  $("#nb-model").textContent = `Examiner: ${model()}`;
});

// ------------------------------------------------------------ upload
async function upload(file) {
  $("#file-label").textContent = `Reading ${file.name}…`;
  const fd = new FormData();
  fd.append("notebook", file);
  const seed = new URLSearchParams(location.search).get("seed");   // ?seed=7 for a repeatable demo
  if (seed) fd.append("seed", seed);
  const r = await fetch("/api/upload", { method: "POST", body: fd });
  const d = await r.json();
  if (!r.ok) { $("#file-label").textContent = d.error; return; }
  Object.assign(state, { session: d.session, plan: d.plan, q: 0, scores: {} });
  $("#file-label").textContent = d.file;
  $("#nb-title").textContent = d.title;
  $("#nb-file").textContent = `${d.file} · split into ${d.sections} sections, ${d.plan.length} questions`;
  $("#empty").hidden = true;
  entries.innerHTML = "";
  $("#chat").innerHTML = "";
  renderPlan();
  ask(0);
}
$("#file").addEventListener("change", e => e.target.files[0] && upload(e.target.files[0]));
const drop = $("#drop");
drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("over");
  if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); });

function renderPlan() {
  $("#plan").innerHTML = state.plan.map((s, i) => {
    const sc = state.scores[i];
    const cls = i === state.q && sc === undefined ? "now" : sc !== undefined ? "done" : "";
    return `<li class="${cls}" title="${s.title} (${s.cite})"><span class="t">${s.title}</span><span class="s">${sc ?? ""}</span></li>`;
  }).join("");
  $("#finish").hidden = Object.keys(state.scores).length === 0;
}

// ------------------------------------------------------------ viva
async function ask(q) {
  state.q = q;
  renderPlan();
  const el = $("#entry-tpl").content.firstElementChild.cloneNode(true);
  entries.append(el);
  $(".qno", el).textContent = `Q${q + 1}`;
  $(".cite", el).textContent = `From ${state.plan[q].cite}: ${state.plan[q].title}`;
  const qEl = $(".question", el), status = $(".status", el);
  qEl.classList.add("typing");
  el.scrollIntoView({ behavior: "smooth", block: "start" });
  const stop = ticking(status, `${model()} is writing the question…`);
  try {
    await stream("/api/question", { q, model: model() }, t => { qEl.textContent += t; });
    const secs = stop();
    status.textContent = `Asked by ${model()} in ${secs.toFixed(1)} s`;
    qEl.classList.remove("typing");
    withCode(qEl, qEl.textContent);
    $(".answer", el).hidden = false;
    $(".actions", el).hidden = false;
    $(".answer", el).focus();
  } catch (e) { stop(); qEl.classList.remove("typing"); showError(status, e); return; }

  $(".submit", el).onclick = () => submit(q, el);
  $(".skip", el).onclick = () => submit(q, el, true);
  $(".answer", el).addEventListener("keydown", e => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit(q, el);
  });
}

async function submit(q, el, skipped = false) {
  const ans = skipped ? "" : $(".answer", el).value.trim();
  const btn = $(".submit", el), status = $(".status", el);
  btn.disabled = true;
  $(".answer", el).readOnly = true;
  const stop = ticking(status, `${model()} is marking your answer…`);
  try {
    const g = await postJSON("/api/grade", { q, model: model(), answer: ans });
    stop();
    status.textContent = `Marked by ${model()} in ${g.seconds} s against ${g.cite}`;
    $(".actions", el).hidden = true;
    const r = $(".remarks", el);
    withCode($(".verdict", r), g.verdict);
    withCode($(".got", r), g.got_right || "Nothing yet.");
    withCode($(".missed", r), g.missed || "Nothing important.");
    withCode($(".model-answer", r), g.model_answer);
    const a = $(".answer", el);                 // shrink the answer box to its text
    a.style.height = "auto"; a.style.minHeight = "0"; a.rows = 1;
    a.style.height = Math.ceil(a.scrollHeight / 32) * 32 + "px";
    $(".timing", r).textContent = "";
    r.hidden = false;
    const mark = $(".mark", el), score = $(".score", el);
    mark.removeAttribute("hidden"); mark.classList.add("draw");   // SVG has no .hidden property
    score.innerHTML = `${g.score}<small>/10</small>`; score.hidden = false;
    state.scores[q] = g.score;
    if (q + 1 < state.plan.length) ask(q + 1);
    else { renderPlan(); showSheet(); }
  } catch (e) {
    stop(); showError(status, e);
    btn.disabled = false; $(".answer", el).readOnly = false;
  }
}

async function showSheet() {
  const d = await postJSON("/api/summary", {});
  const rows = d.rows.map(r => `<tr><td>Q${r.q}</td><td>${r.title}</td><td>${r.cite}</td><td class="n">${r.score}</td></tr>`).join("");
  const box = document.createElement("section");
  box.className = "sheet";
  box.innerHTML = `<h2>Marks sheet</h2>
    <table><tr><th>No.</th><th>Topic</th><th>Checked against</th><th style="text-align:right">Marks</th></tr>${rows}
    <tr class="total"><td></td><td>Average</td><td></td><td class="n">${d.average}</td></tr></table>
    ${d.weakest ? `<p class="note">Revise ${d.weakest.cite} first: “${d.weakest.title}” scored ${d.weakest.score}/10.</p>` : ""}`;
  entries.append(box);
  box.scrollIntoView({ behavior: "smooth", block: "start" });
}
$("#finish").onclick = showSheet;

// ------------------------------------------------------------ ask mode
function setTab(ask) {
  $("#tab-viva").setAttribute("aria-selected", !ask);
  $("#tab-ask").setAttribute("aria-selected", ask);
  $("#viva").hidden = ask; $("#ask").hidden = !ask;
  if (ask) $("#ask-input").focus();
}
$("#tab-viva").onclick = () => setTab(false);
$("#tab-ask").onclick = () => setTab(true);

function addMsg(who, text) {
  const m = document.createElement("div");
  m.className = `msg ${who}`;
  m.innerHTML = `<span class="who">${who === "you" ? "You" : "Notes"}</span><p class="text"></p>`;
  $(".text", m).textContent = text;
  $("#chat").append(m);
  return $(".text", m);
}

$("#ask-form").addEventListener("submit", async e => {
  e.preventDefault();
  const input = $("#ask-input"), query = input.value.trim();
  if (!query) return;
  if (!state.session) { addMsg("bot", "Upload a notebook first, then ask about it."); return; }
  addMsg("you", query);
  input.value = "";
  const out = addMsg("bot", "");
  out.classList.add("typing");
  $("#ask-btn").disabled = true;
  const t0 = performance.now();
  try {
    await stream("/api/ask", { query, model: model() }, t => { out.textContent += t; });
    withCode(out, out.textContent);
    out.insertAdjacentHTML("afterend",
      `<p class="timing ask-time">Answered by ${model()} in ${((performance.now() - t0) / 1000).toFixed(1)} s</p>`);
  } catch (err) { out.textContent = err.message; out.style.color = "var(--red)"; }
  out.classList.remove("typing");
  $("#ask-btn").disabled = false;
});
$("#ask-input").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#ask-form").requestSubmit(); }
});

loadModels();
