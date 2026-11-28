// Pitch demo page: layout B (presenter reveal). Talks only to this server; loads nothing from the network.
"use strict";

const $ = (s) => document.querySelector(s);
const PANELS = ["top", "heat", "tissue", "bio", "cav"];
const TISSUE_COLOURS = { TUM: "#c2362b", STR: "#c79a5b", LYM: "#2a5fb8", NORM: "#3f9b63", MUC: "#8a5cc2",
  DEB: "#8b8f97", MUS: "#d27aa0", ADI: "#e2c75a", BACK: "#cfd2d8" };
const state = { patients: [], examples: [], results: [], cur: 0, heatTile: null, heat: {}, heatScale: 0.3,
  revealed: [], health: null };

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;",
  '"': "&quot;", "'": "&#39;" }[c]));
const pc = (x) => `${Math.round(100 * x)}%`;
const sign = (x) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(2);
const logitColour = (l) => {
  const a = Math.min(1, Math.abs(l) / 2);
  return l >= 0 ? `rgba(194,54,43,${0.25 + 0.75 * a})` : `rgba(42,95,184,${0.25 + 0.75 * a})`;
};

function toast(msg, ms = 5000) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), ms);
}

function busy(on, text) {
  $("#busy").hidden = !on;
  if (text) $("#busy-text").textContent = text;
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (e) { /* not JSON */ }
    throw new Error(msg);
  }
  return r.json();
}

// ------------------------------------------------------------------ status
async function pollHealth() {
  try {
    const h = (state.health = await api("/api/health"));
    const dev = h.gpu ? `${h.device} · ${esc(h.gpu)}` : h.device;
    let dot = "", text;
    if (h.error) { dot = "err"; text = `models failed: ${esc(h.error)}`; }
    else if (!h.models_ready) text = "loading models…";
    else if (!h.examples_ready) { dot = "ready"; text = "ready · preparing examples…"; }
    else { dot = "ready"; text = "ready"; }
    if (!h.tiles_complete) { dot = "err"; text = "challenge tiles missing"; }
    $("#status").innerHTML = `<span class="dot ${dot}"></span>${text} · <b>${dev}</b>`;
    if (!(h.models_ready && h.examples_ready) && !h.error) setTimeout(pollHealth, 1500);
  } catch (e) {
    $("#status").innerHTML = `<span class="dot err"></span>server not reachable`;
    setTimeout(pollHealth, 3000);
  }
}

// ------------------------------------------------------------------ start screen
async function loadPatients() {
  const j = await api("/api/patients");
  state.patients = j.patients;
  state.examples = j.examples;
  const byId = Object.fromEntries(j.patients.map((p) => [p.patient_id, p]));
  $("#examples").innerHTML = j.examples.map((e) => {
    const p = byId[e.patient_id];
    return `<button class="ex" data-id="${esc(e.patient_id)}"><img src="/api/tile/${esc(p.thumb)}" alt="">
      <div><h3>${esc(e.title)}</h3><div class="id">${esc(e.patient_id)}</div><p>${esc(e.note)}</p></div></button>`;
  }).join("");
  $("#examples").onclick = (ev) => {
    const b = ev.target.closest(".ex");
    if (b) scorePatient(b.dataset.id);
  };
  search();
}

function search() {
  const q = $("#q").value.trim().toUpperCase();
  const hits = state.patients.filter((p) => !q || p.patient_id.includes(q)).slice(0, 40);
  $("#hits").innerHTML = hits.map((p) => `<li data-id="${esc(p.patient_id)}"><code>${esc(p.patient_id)}</code>
    <span>${p.split} · ${p.organ} · ${p.n_tiles} tiles${p.label ? " · " + p.label : ""}</span></li>`).join("")
    || `<li class="empty">No patient matches.</li>`;
}

async function scorePatient(id) {
  const p = state.patients.find((x) => x.patient_id === id);
  busy(true, `Scoring ${p ? p.n_tiles : ""} tiles of ${id}…`);
  try {
    showResults([(await api(`/api/score/patient/${encodeURIComponent(id)}`, { method: "POST" })).result]);
  } catch (e) { toast(e.message); } finally { busy(false); }
}

async function upload(files) {
  files = [...files].filter((f) => !f.name.startsWith("."));
  if (!files.length) return;
  const fd = new FormData();
  files.forEach((f) => fd.append("files", f, f.name));
  busy(true, `Scoring ${files.length} uploaded file${files.length > 1 ? "s" : ""}…`);
  try {
    const j = await api("/api/score/upload", { method: "POST", body: fd });
    if (j.rejected.length) {
      const first = j.rejected.slice(0, 3).map((r) => `${r.filename}: ${r.reason}`).join("; ");
      toast(`${j.rejected.length} file${j.rejected.length > 1 ? "s" : ""} skipped. ${first}${j.rejected.length > 3 ? "…" : ""}`, 8000);
    }
    if (j.results.length) showResults(j.results);
    else if (!j.rejected.length) toast("Nothing to score.");
  } catch (e) { toast(e.message); } finally { busy(false); }
}

async function filesFromDrop(dt) {
  const out = [];
  const walk = (entry) => new Promise((resolve) => {
    if (entry.isFile) entry.file((f) => { out.push(f); resolve(); }, () => resolve());
    else if (entry.isDirectory) {
      const reader = entry.createReader(), all = [];
      const next = () => reader.readEntries(async (batch) => {
        if (!batch.length) { await Promise.all(all.map(walk)); resolve(); }
        else { all.push(...batch); next(); }
      }, () => resolve());
      next();
    } else resolve();
  });
  const entries = [...dt.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  if (entries.length) await Promise.all(entries.map(walk));
  else out.push(...dt.files);
  return out;
}

// ------------------------------------------------------------------ result screen
function showResults(results) {
  state.results = results;
  $("#start").hidden = true;
  $("#result").hidden = false;
  const sw = $("#switcher");
  sw.hidden = results.length < 2;
  sw.innerHTML = results.map((r, k) => `<button data-k="${k}">${esc(r.patient_id || "Unknown origin")}
    · ${r.tiles.length} tile${r.tiles.length > 1 ? "s" : ""}</button>`).join("");
  select(0);
  window.scrollTo(0, 0);
}

function select(k) {
  state.cur = k;
  [...$("#switcher").children].forEach((b, j) => b.classList.toggle("cur", j === k));
  hideAll();
  render(state.results[k]);
}

const cur = () => state.results[state.cur];

function render(r) {
  renderVerdict(r);
  renderTop(r);
  const P = r.panels, t = P.top;
  const def = r.logit == null ? null : (r.logit >= 0 ? t.msi[0] ?? t.mss[0] : t.mss[0] ?? t.msi[0]);
  setHeatTile(r, def ?? null);
  renderTissue(r);
  renderBio(r);
  $("#p-cav").innerHTML = `<h2>Caveats</h2><ul class="cav">${P.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>`;
}

function renderVerdict(r) {
  const v = r.panels.verdict;
  const who = `<code>${esc(r.patient_id || "Unknown origin")}</code>` +
    (r.organ ? ` · ${r.organ}` : "") + ` · ${r.tiles.length} tile${r.tiles.length > 1 ? "s" : ""}` +
    (r.split ? ` · ${r.split === "train" ? "training" : "test"} patient` : "");
  if (v.word == null) {
    $("#p-verdict").innerHTML = `<h2>Verdict</h2><div class="v-word">No call</div>
      <p class="v-meta">${who}</p><p class="v-context">${esc(v.context)}</p>`;
    return;
  }
  const truth = v.label == null ? `<span class="truth none">No label: ${r.split === "test" ? "test patient" : "origin unknown"}</span>`
    : `<span class="truth ${v.correct ? "right" : "wrong"}">True label: ${esc(v.label)} · ${v.correct ? "correct" : "wrong"}</span>`;
  $("#p-verdict").innerHTML = `<h2>Verdict · ${esc(r.model_name)}</h2>
    <div class="v-head"><div class="v-word ${v.word === "MSI-like" ? "msi" : "mss"}">${v.word}</div>
      <div class="v-score">score <b>${v.score.toFixed(2)}</b></div></div>
    <p class="v-meta">${who}</p>
    <div class="scale"><div class="cut"></div><div class="pin" style="left:${(100 * v.score).toFixed(1)}%"></div></div>
    <div class="scale-l"><span>0 · MSS-like</span><span>cut-off 0.5</span><span>1 · MSI-like</span></div>
    <p class="v-context">${esc(v.context[0].toUpperCase() + v.context.slice(1))}.</p>
    ${truth}
    <p class="v-meta">${esc(v.route)}</p>
    <div class="why"><b>Why:</b> ${esc(r.panels.why)}</div>`;
}

function tileHTML(r, i, cls = "") {
  const t = r.tiles[i];
  return `<button class="tile ${cls}" data-i="${i}" style="--c:${logitColour(t.logit)}" title="Tile ${i + 1}: score ${sign(t.logit)}">
    <img src="${t.src}" alt="" loading="lazy"><span class="b">${sign(t.logit)}</span></button>`;
}

function renderTop(r) {
  const t = r.panels.top;
  const row = (title, colour, ids, none) => `<div class="tiles-row"><h3><span class="sq" style="background:${colour}"></span>${title}</h3>
    ${ids.length ? `<div class="grid">${ids.map((i) => tileHTML(r, i)).join("")}</div>` : `<p class="empty">${none}</p>`}</div>`;
  const s = t.skipped, n = s.blank + s.colour + s.not_tumour;
  const parts = [s.blank && `${s.blank} mostly blank`, s.colour && `${s.colour} colour failure${s.colour > 1 ? "s" : ""}`,
    s.not_tumour && `${s.not_tumour} not tumour`].filter(Boolean).join(", ");
  const skipped = r.tiles.filter((x) => x.status !== "scored");
  $("#p-top").innerHTML = `<h2>Top tiles · ${t.n_scored} of ${t.n_tiles} scored</h2>
    ${row("Pushing towards MSI", "var(--msi)", t.msi, "No tile pushes towards MSI.")}
    ${row("Pushing towards MSS", "var(--mss)", t.mss, "No tile pushes towards MSS.")}
    <p class="note">Each number is the tile's own score (log-odds). The patient's score is exactly their mean.
    Click a tile to see what drives it.</p>
    ${n ? `<p class="note"><button class="skipped" id="show-skipped">${n} tile${n > 1 ? "s" : ""} skipped: ${parts}</button></p>
      <div class="skipgrid" id="skipgrid" hidden>${skipped.map((x) => `<figure><img src="${x.src}" alt="" loading="lazy">
      ${x.status === "not_tumour" ? esc(x.tissue) : x.status}</figure>`).join("")}</div>` : ""}`;
  const b = $("#show-skipped");
  if (b) b.onclick = () => ($("#skipgrid").hidden = !$("#skipgrid").hidden);
  $("#p-top").querySelectorAll(".grid .tile").forEach((el) => (el.onclick = () => {
    setHeatTile(cur(), +el.dataset.i);
    reveal("heat");
    $("#p-heat").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }));
}

// ------------------------------------------------------------------ heatmap
function setHeatTile(r, i) {
  state.heatTile = i;
  document.querySelectorAll("#p-top .tile").forEach((el) => el.classList.toggle("cur", +el.dataset.i === i));
  if (i == null) {
    $("#p-heat").innerHTML = `<h2>Heatmap</h2><p class="empty">No scored tile to explain.</p>`;
    return;
  }
  const t = r.tiles[i];
  $("#p-heat").innerHTML = `<h2>Heatmap · tile ${i + 1}</h2>
    <div class="heat"><div class="heat-view on"><img src="${t.src}" alt=""><canvas width="8" height="8"></canvas></div>
    <div class="heat-side"><p class="big">This tile scores <b>${sign(t.logit)}</b>
      (${t.logit >= 0 ? "towards MSI" : "towards MSS"}).</p>
      <p id="heat-read" class="note">Measuring what drives it…</p>
      <div class="legend"><span>towards MSS</span><span class="ramp"></span><span>towards MSI</span></div>
      <label class="toggle"><input type="checkbox" id="heat-on" checked> Show heatmap</label>
      <p class="note">Each 56 px window is blurred out in turn, and the tile is scored again. Red: hiding it lowers
      the score, so it pushed towards MSI. Blue: hiding it raises the score. Tissue call: ${esc(t.tissue)}
      (P = ${t.p ? t.p.TUM.toFixed(2) : "–"} tumour).</p></div></div>`;
  $("#heat-on").onchange = (e) => $("#p-heat .heat-view").classList.toggle("on", e.target.checked);
  loadHeat(r, i);
}

async function loadHeat(r, i) {
  const key = `${r.rid}/${i}`;
  try {
    const h = state.heat[key] || (state.heat[key] = await api(`/api/heatmap/${r.rid}/${i}`));
    if (state.heatTile !== i || cur() !== r) return;
    drawHeat(h);
    const n = h.n_tiles, t = r.tiles[i];
    $("#heat-read").innerHTML = t.logit >= 0
      ? `Hiding the hottest region lowers this tile's score by <b>${h.max_drop.toFixed(2)}</b> (the patient's by ${(h.max_drop / n).toFixed(3)}).`
      : `Hiding the most MSS-like region raises this tile's score by <b>${h.max_rise.toFixed(2)}</b> (the patient's by ${(h.max_rise / n).toFixed(3)}).`;
  } catch (e) {
    if (state.heatTile === i) $("#heat-read").textContent = `Heatmap unavailable: ${e.message}`;
  }
}

function drawHeat(h) {
  const g = h.grid, W = g.length, B = W + 1;  // 7 x 7 windows, stride = half a window, cover 8 x 8 blocks
  const vals = [];
  for (let by = 0; by < B; by++) for (let bx = 0; bx < B; bx++) {
    let s = 0, n = 0;
    for (const wy of [by - 1, by]) for (const wx of [bx - 1, bx])
      if (wy >= 0 && wy < W && wx >= 0 && wx < W) { s += g[wy][wx]; n++; }
    vals.push(s / n);
  }
  state.heatScale = Math.max(state.heatScale, ...vals.map(Math.abs));
  const c = $("#p-heat canvas"), ctx = c.getContext("2d"), img = ctx.createImageData(B, B);
  vals.forEach((v, k) => {
    const a = Math.min(1, Math.abs(v) / state.heatScale);
    const [R, G, Bl] = v >= 0 ? [194, 54, 43] : [42, 95, 184];
    img.data.set([R, G, Bl, Math.round(255 * 0.85 * a)], 4 * k);
  });
  ctx.putImageData(img, 0, 0);
}

// ------------------------------------------------------------------ tissue and biology
function renderTissue(r) {
  const T = r.panels.tissue;
  if (!T) { $("#p-tissue").innerHTML = `<h2>Tissue mix</h2><p class="empty">No usable tiles.</p>`; return; }
  const name = (c) => T.names[c] || c;
  const bar = Object.entries(T.shares).map(([c, s]) => `<span title="${name(c)} ${pc(s)}" style="width:${100 * s}%;background:${TISSUE_COLOURS[c] || "#999"}"></span>`).join("");
  const rows = Object.entries(T.shares).map(([c, s]) => `<tr><td><span class="sq" style="background:${TISSUE_COLOURS[c] || "#999"}"></span>${name(c)}</td>
    <td><b>${pc(s)}</b></td><td>${pc(T.median.MSS[c] || 0)}</td><td>${pc(T.median.MSIMUT[c] || 0)}</td></tr>`).join("");
  $("#p-tissue").innerHTML = `<h2>Tissue mix of the usable tiles</h2><div class="stacked">${bar}</div>
    <table class="mix"><tr><th>Tissue</th><th>This patient</th><th>MSS median</th><th>MSIMUT median</th></tr>${rows}</table>
    <p class="note">${r.message && r.message.startsWith("no tile was called tumour")
      ? "No tile reached P(tumour) ≥ 0.5, so the model scored every usable tile, as it did in training."
      : `The model scores tumour tiles only: ${pc(T.scored_share)} of this patient's usable tiles.`} Tissue calls come
    from a probe on the same Phikon embeddings, trained on the public CRC-VAL-HE-7K tissue types.</p>`;
}

function renderBio(r) {
  const Bi = r.panels.biology;
  if (!Bi) { $("#p-bio").innerHTML = `<h2>Biology</h2><p class="empty">No tile passed the nucleus quality check.</p>`; return; }
  const meters = Bi.concepts.map((c) => {
    const max = Math.max(c.max, c.value, c.msi_median, c.mss_median) * 1.08;
    const at = (x) => `${(100 * x / max).toFixed(1)}%`;
    return `<div class="meter"><div class="name">${c.name}</div>
      <div class="track"><div class="fill" style="width:${at(c.value)}"></div>
        <div class="tick mss" style="left:${at(c.mss_median)}" title="MSS median"></div>
        <div class="tick msi" style="left:${at(c.msi_median)}" title="MSIMUT median"></div></div>
      <div class="pct">${pc(c.value)} · above ${c.pct_mss}% of MSS patients</div></div>`;
  }).join("");
  let bridge = "";
  if (Bi.til_r != null) {
    const rr = Bi.til_r;
    bridge = rr >= 0.2 ? `The tiles the model scores highest are the TIL-rich ones (Spearman r = ${rr.toFixed(2)}).`
      : rr <= -0.2 ? `The tiles the model scores highest are the TIL-poor ones (Spearman r = ${rr.toFixed(2)}).`
      : `In this patient, tile scores and TIL share are unrelated (Spearman r = ${rr.toFixed(2)}).`;
  }
  $("#p-bio").innerHTML = `<h2>Named biology, against the training patients</h2>${meters}
    <div class="ticks-l"><span><i style="background:var(--mss)"></i>MSS median</span><span><i style="background:var(--msi)"></i>MSIMUT median</span></div>
    ${bridge ? `<p class="bridge">${bridge}</p>` : ""}
    <p class="note">Shares of PLIP's zero-shot prompts over ${Bi.n_tiles} quality-checked tiles. PLIP is a separate model:
    these shares test whether the biology agrees with the call. The classifier never sees them.</p>`;
}

// ------------------------------------------------------------------ presenter reveal
function setShown(p, on) {
  $(`#p-${p}`).classList.toggle("shown", on);
  $(`.sw[data-p="${p}"]`).classList.toggle("on", on);
  state.revealed = state.revealed.filter((x) => x !== p);
  if (on) state.revealed.push(p);
}
function reveal(p) { setShown(p, true); }
function toggle(p) { setShown(p, !$(`#p-${p}`).classList.contains("shown")); }
function hideAll() { PANELS.forEach((p) => setShown(p, false)); }
function next() {
  const p = PANELS.find((x) => !state.revealed.includes(x));
  if (p) { reveal(p); $(`#p-${p}`).scrollIntoView({ behavior: "smooth", block: "nearest" }); }
}
function back() { const p = state.revealed[state.revealed.length - 1]; if (p) setShown(p, false); }
function home() { $("#result").hidden = true; $("#start").hidden = false; }

document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "Escape") { home(); return; }
  if ($("#result").hidden) return;
  if (["ArrowRight", "PageDown", " "].includes(e.key)) { e.preventDefault(); next(); }
  else if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); back(); }
  else if (e.key === "0") hideAll();
  else if (/^[1-5]$/.test(e.key)) toggle(PANELS[+e.key - 1]);
});

// ------------------------------------------------------------------ wiring
$("#rail").onclick = (e) => { const b = e.target.closest(".sw[data-p]"); if (b) toggle(b.dataset.p); };
$("#switcher").onclick = (e) => { const b = e.target.closest("button[data-k]"); if (b) select(+b.dataset.k); };
$("#home").onclick = home;
$("#q").oninput = search;
$("#q").onkeydown = (e) => {
  if (e.key === "Enter") { const first = $("#hits li[data-id]"); if (first) scorePatient(first.dataset.id); }
};
$("#hits").onclick = (e) => { const li = e.target.closest("li[data-id]"); if (li) scorePatient(li.dataset.id); };
$("#random").onclick = () => scorePatient(state.patients[Math.floor(Math.random() * state.patients.length)].patient_id);
$("#files").onchange = (e) => { upload(e.target.files); e.target.value = ""; };
$("#folder").onchange = (e) => { upload(e.target.files); e.target.value = ""; };
const drop = $("#drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
drop.addEventListener("drop", async (e) => { e.preventDefault(); upload(await filesFromDrop(e.dataTransfer)); });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

pollHealth();
loadPatients().catch((e) => toast(`Could not load patients: ${e.message}`));
