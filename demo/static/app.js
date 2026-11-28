// Pitch demo page: layout B (presenter reveal). Talks only to this server; loads nothing from the network.
"use strict";

const $ = (s) => document.querySelector(s);
const LAYERS = ["heatmap", "lymphocytes", "tumour_nuclei", "mucin", "necrosis", "hematoxylin", "score", "tissue", "excluded"];
const SEG = ["lymphocytes", "tumour_nuclei", "mucin", "necrosis", "hematoxylin"];
const TISSUE_COLOURS = { TUM: "#c2362b", STR: "#c79a5b", LYM: "#2a5fb8", NORM: "#3f9b63", MUC: "#8a5cc2",
  DEB: "#8b8f97", MUS: "#d27aa0", ADI: "#e2c75a", BACK: "#cfd2d8" };
const state = { patients: [], examples: [], results: [], cur: 0, heatTile: null, heat: {}, heatScale: 0.3,
  on: new Set(["score"]), sel: null, order: [], segCache: {}, health: null };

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
    let dot = "", text;
    if (h.error) { dot = "err"; text = `models failed: ${esc(h.error)}`; }
    else if (!h.models_ready) text = "loading models…";
    else if (!h.examples_ready) { dot = "ready"; text = "ready · preparing examples…"; }
    else { dot = "ready"; text = "ready"; }
    if (!h.tiles_complete) { dot = "err"; text = "challenge tiles missing"; }
    $("#status").innerHTML = `<span class="dot ${dot}"></span>${text}`;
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
  render(state.results[k]);
}

const cur = () => state.results[state.cur];

function render(r) {
  renderVerdict(r);
  const scored = r.tiles.filter((t) => t.status === "scored").sort((a, b) => b.logit - a.logit);
  const skipped = r.tiles.filter((t) => t.status !== "scored");
  state.order = [...scored, ...skipped].map((t) => t.i);
  renderStrip(r, scored.length, skipped.length);
  const t = r.panels.top;
  const def = r.logit == null ? state.order[0] : (r.logit >= 0 ? t.msi[0] ?? t.mss[0] : t.mss[0] ?? t.msi[0]);
  selectTile(def ?? state.order[0]);
  renderTissue(r);
  renderBio(r);
  $("#p-cav").innerHTML = `<h2>Caveats</h2><ul class="cav">${r.panels.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>`;
  applyLayers();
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

function renderStrip(r, nScored, nSkipped) {
  $("#strip-title").textContent = `All ${r.tiles.length} tiles · ${nScored} scored, most MSI-like first` +
    (nSkipped ? ` · ${nSkipped} skipped at the end` : "");
  $("#strip").innerHTML = state.order.map((i) => {
    const t = r.tiles[i], skip = t.status !== "scored";
    const why = { blank: "mostly blank", colour: "colour failure", not_tumour: "not tumour" }[t.status];
    const badge = skip ? `<span class="b">${why}</span>` : `<span class="b">${sign(t.logit)}</span>`;
    const tis = t.tissue ? `<span class="t" style="background:${TISSUE_COLOURS[t.tissue] || "#666"}">${esc(t.tissue)}</span>` : "";
    return `<button class="tile ${skip ? "skip" : ""}" data-i="${i}" style="--c:${skip ? "transparent" : logitColour(t.logit)}"
      title="Tile ${i + 1}${skip ? ": skipped, " + why : ": score " + sign(t.logit)}">
      <img class="base" src="${t.src}" alt="" loading="lazy">
      <img class="ov L-hematoxylin" alt=""><canvas class="ov L-heatmap" width="8" height="8"></canvas>
      ${SEG.filter((x) => x !== "hematoxylin").map((x) => `<img class="ov L-${x}" alt="">`).join("")}
      ${badge}${tis}</button>`;
  }).join("");
}

function selectTile(i) {
  const r = cur();
  state.sel = i;
  document.querySelectorAll("#strip .tile").forEach((el) => el.classList.toggle("cur", +el.dataset.i === i));
  const t = r.tiles[i];
  $("#stage-img").src = t.src;
  SEG.forEach((x) => $(`#L-${x}`).removeAttribute("src"));
  const c = $("#L-heatmap");
  c.getContext("2d").clearRect(0, 0, c.width, c.height);
  stageInfo();
  loadSeg(r, i).then((L) => {
    if (state.sel !== i || cur() !== r || !L) return;
    SEG.forEach((x) => ($(`#L-${x}`).src = L[x].src));
    stageInfo();
  });
  if (state.on.has("heatmap")) loadHeat(r, i);
}

function stageInfo() {
  const r = cur(), i = state.sel, t = r.tiles[i];
  const L = state.segCache[`${r.rid}/${i}`], h = state.heat[`${r.rid}/${i}`];
  const head = t.status === "scored"
    ? `Tile ${i + 1}: score <b>${sign(t.logit)}</b> (${t.logit >= 0 ? "towards MSI" : "towards MSS"})`
    : `Tile ${i + 1}: <b>skipped</b> (${{ blank: "mostly blank", colour: "colour failure", not_tumour: "not tumour" }[t.status]}), not part of the score`;
  const tis = t.tissue ? ` · tissue call ${esc(t.tissue)} (P tumour ${t.p.TUM.toFixed(2)})` : "";
  let heat = "";
  if (state.on.has("heatmap")) {
    if (t.status !== "scored") heat = "No heatmap: this tile is not scored.";
    else if (!h) heat = "Measuring what drives this tile…";
    else heat = t.logit >= 0
      ? `Heatmap: hiding the hottest region lowers this tile's score by <b>${h.max_drop.toFixed(2)}</b>.`
      : `Heatmap: hiding the most MSS-like region raises this tile's score by <b>${h.max_rise.toFixed(2)}</b>.`;
  }
  const seg = L ? `Found ${L.lymphocytes.count ?? 0} lymphocytes and ${L.tumour_nuclei.count ?? 0} large tumour-like nuclei` +
    `; mucin ${pc(L.mucin.frac)}, necrosis ${pc(L.necrosis.frac)} of the tile.` : "";
  $("#stage-info").innerHTML = `<div>${head}${tis}</div><div>${heat}</div><div class="note">${seg}
    Cell layers come from classical image analysis (WP3), not from the classifier.</div>`;
}

async function loadSeg(r, i) {
  const key = `${r.rid}/${i}`;
  if (!state.segCache[key]) {
    try { state.segCache[key] = await api(`/api/layers/${r.rid}/${i}`); } catch (e) { return null; }
  }
  return state.segCache[key];
}

async function loadHeat(r, i) {
  if (r.tiles[i].status !== "scored") { stageInfo(); return; }
  const key = `${r.rid}/${i}`;
  try {
    const h = state.heat[key] || (state.heat[key] = await api(`/api/heatmap/${r.rid}/${i}`));
    if (cur() !== r) return;
    if (state.sel === i) drawHeat($("#L-heatmap"), h);
    const thumb = $(`#strip .tile[data-i="${i}"] .L-heatmap`);
    if (thumb) drawHeat(thumb, h);
    if (state.sel === i) stageInfo();
  } catch (e) {
    if (state.sel === i) $("#stage-info").insertAdjacentHTML("beforeend", `<div>Heatmap unavailable: ${esc(e.message)}</div>`);
  }
}

function drawHeat(c, h) {
  const g = h.grid, W = g.length, B = W + 1;  // 7 x 7 windows, stride = half a window, cover 8 x 8 blocks
  const vals = [];
  for (let by = 0; by < B; by++) for (let bx = 0; bx < B; bx++) {
    let s = 0, n = 0;
    for (const wy of [by - 1, by]) for (const wx of [bx - 1, bx])
      if (wy >= 0 && wy < W && wx >= 0 && wx < W) { s += g[wy][wx]; n++; }
    vals.push(s / n);
  }
  state.heatScale = Math.max(state.heatScale, ...vals.map(Math.abs));
  const ctx = c.getContext("2d"), img = ctx.createImageData(B, B);
  vals.forEach((v, k) => {
    const a = Math.min(1, Math.abs(v) / state.heatScale);
    const [R, G, Bl] = v >= 0 ? [194, 54, 43] : [42, 95, 184];
    img.data.set([R, G, Bl, Math.round(255 * 0.85 * a)], 4 * k);
  });
  ctx.putImageData(img, 0, 0);
}

// ------------------------------------------------------------------ layers (the toggles are filters on the image)
function applyLayers() {
  const on = state.on, r = cur();
  document.querySelectorAll("#layers .sw[data-l]").forEach((b) => b.classList.toggle("on", on.has(b.dataset.l)));
  ["heatmap", ...SEG].forEach((x) => $(`#L-${x}`).classList.toggle("on", on.has(x)));
  $("#stage").classList.toggle("dim", on.has("heatmap"));
  const strip = $("#strip");
  strip.classList.toggle("show-score", on.has("score"));
  strip.classList.toggle("show-tissue", on.has("tissue"));
  strip.classList.toggle("show-excluded", on.has("excluded"));
  strip.classList.toggle("dim", on.has("heatmap"));
  ["heatmap", ...SEG].forEach((x) => strip.querySelectorAll(`.L-${x}`).forEach((el) => el.classList.toggle("on", on.has(x))));
  if (r && on.has("heatmap") && state.sel != null) loadHeat(r, state.sel);
  if (r && SEG.some((x) => on.has(x))) fillThumbs(r);
  if (r && state.sel != null) stageInfo();
}

async function fillThumbs(r) {
  // Segmentation overlays for every thumbnail, four requests at a time, so a layer covers the whole patient.
  const todo = state.order.filter((i) => !$(`#strip .tile[data-i="${i}"] .L-lymphocytes`)?.src);
  const worker = async () => {
    while (todo.length) {
      const i = todo.shift(), L = await loadSeg(r, i);
      if (cur() !== r || !L) return;
      const el = $(`#strip .tile[data-i="${i}"]`);
      if (el) SEG.forEach((x) => (el.querySelector(`.L-${x}`).src = L[x].src));
    }
  };
  await Promise.all([worker(), worker(), worker(), worker()]);
}

function toggleLayer(x) {
  state.on.has(x) ? state.on.delete(x) : state.on.add(x);
  applyLayers();
}

function step(d) {
  const k = state.order.indexOf(state.sel);
  const n = state.order[Math.min(state.order.length - 1, Math.max(0, k + d))];
  if (n != null && n !== state.sel) selectTile(n);
}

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
      <div class="pct">${pc(c.value)} · above ${c.pct_mss}% of MSS</div></div>`;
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

function home() { $("#result").hidden = true; $("#start").hidden = false; }

document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "Escape") { home(); return; }
  if ($("#result").hidden) return;
  if (["ArrowRight", "PageDown"].includes(e.key)) { e.preventDefault(); step(1); }
  else if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); step(-1); }
  else if (e.key === "0") { state.on.clear(); applyLayers(); }
  else if (/^[1-9]$/.test(e.key)) toggleLayer(LAYERS[+e.key - 1]);
});

// ------------------------------------------------------------------ wiring
$("#layers").onclick = (e) => { const b = e.target.closest(".sw[data-l]"); if (b) toggleLayer(b.dataset.l); };
$("#strip").onclick = (e) => { const b = e.target.closest(".tile[data-i]"); if (b) selectTile(+b.dataset.i); };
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
