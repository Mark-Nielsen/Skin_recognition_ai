"use strict";
// Case Hardened Pattern Finder frontend: upload → /api/predict (router → specialist) → skin + result cards.
// No frameworks.

const MAX_MB = 15;
const OK_EXT = [".jpg", ".jpeg", ".png"];
const OK_MIME = ["image/jpeg", "image/png"];
const VIEW_NAMES = { front: "Front", back: "Back", top: "Top" };

const $ = (id) => document.getElementById(id);
const drop = $("drop"), fileInput = $("file"), errBox = $("error"), work = $("work");
const preview = $("preview"), againBtn = $("again"), loading = $("loading"), lowconf = $("lowconf");
const cards = $("cards"), meta = $("meta"), modal = $("modal");
const skinBox = $("skin"), skinName = $("skin-name"), skinProb = $("skin-prob"), skinSelect = $("skin-select");
const skinLabel = $("skin-label"), skinHint = $("skin-hint"), nospec = $("nospec");

let currentFile = null, cropper = null, lastResult = null, lastCrop = null, busy = false;

function showError(msg) {
  errBox.textContent = msg;
  errBox.hidden = !msg;
}

function validateFile(f) {
  const name = (f.name || "").toLowerCase();
  const extOk = OK_EXT.some((e) => name.endsWith(e));
  const mimeOk = !f.type || OK_MIME.includes(f.type);
  if (!extOk || !mimeOk) return "File type not allowed. Please upload a .jpg, .jpeg or .png image.";
  if (f.size > MAX_MB * 1024 * 1024) return `The file is too large. The maximum size is ${MAX_MB} MB.`;
  if (f.size === 0) return "The file is empty.";
  return null;
}

// --- model list: Auto (router) or a specialist ------------------------------
async function loadItems() {
  skinSelect.append(new Option("Auto – detect the skin", ""));
  try {
    const res = await fetch("/api/items");
    if (!res.ok) return;
    const items = await res.json();
    skinSelect.append(...items.map((it) => {
      const o = new Option(it.available ? `${it.name} specialist` : `${it.name} (not trained yet)`, it.id);
      o.disabled = !it.available;
      return o;
    }));
  } catch { /* only Auto is offered */ }
}

function handleFile(f) {
  if (!f || busy) return;
  const problem = validateFile(f);
  if (problem) { showError(problem); return; }
  showError("");
  currentFile = f;
  lastCrop = null;
  if (cropper) { cropper.destroy(); cropper = null; }
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(f);
  work.hidden = false;
  cards.innerHTML = "";
  meta.textContent = "";
  lowconf.hidden = true;
  nospec.hidden = true;
  skinBox.hidden = true;
  preview.onload = () => {
    cropper = new Cropper(preview, {
      viewMode: 1, autoCrop: false, background: false, zoomable: false, movable: false,
      rotatable: false, scalable: false, checkOrientation: false,
    });
    analyse(null);
  };
}

async function analyse(crop) {
  if (!currentFile || busy) return;
  busy = true;
  againBtn.disabled = true;
  skinSelect.disabled = true;
  loading.hidden = false;
  showError("");
  lastCrop = crop;
  const fd = new FormData();
  fd.append("file", currentFile, currentFile.name);
  if (crop) fd.append("crop", JSON.stringify(crop));
  if (skinSelect.value) fd.append("item", skinSelect.value);
  try {
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    let data = null;
    try { data = await res.json(); } catch { /* non-JSON response */ }
    if (!res.ok) throw new Error((data && data.error) || `Server error (${res.status}). Please try again.`);
    lastResult = data;
    render(data);
  } catch (e) {
    showError(e.message === "Failed to fetch" ? "Could not reach the server." : e.message);
  } finally {
    busy = false;
    loading.hidden = true;
    againBtn.disabled = !currentFile;
    skinSelect.disabled = false;
  }
}

const pct = (p) => `${Math.round(p * 100)} %`;

function render(data) {
  const c = data.crop_used;
  if (cropper && c && c.w > 0) {
    cropper.crop();
    cropper.setData({ x: c.x, y: c.y, width: c.w, height: c.h });
  }
  skinBox.hidden = false;
  skinLabel.textContent = data.item_forced ? "Specialist" : "Detected skin";
  skinName.textContent = data.item.name;
  skinProb.textContent = data.item_forced ? "chosen by you" : pct(data.item.probability);
  skinHint.hidden = data.item_forced;
  nospec.hidden = data.specialist_available !== false;
  const others = (data.item_candidates || []).filter((o) => o.id !== data.item.id && o.probability >= 0.05);
  skinProb.title = others.length ? "Also possible: " + others.map((o) => `${o.name} (${pct(o.probability)})`).join(", ") : "";
  lowconf.hidden = !data.low_confidence;
  cards.innerHTML = "";
  data.results.forEach((r) => cards.appendChild(card(r)));
  const t = data.timing_ms || {};
  meta.textContent = `${data.auto_crop ? "The skin was located automatically." : "The whole image / your crop was used."} `
    + `Time: ${Math.round(t.total || 0)} ms. Confidence is relative between the top candidates.`;
  if (!data.results.length) meta.textContent = "";
}

function refImg(view, url, matched) {
  const d = document.createElement("div");
  d.className = `ref ${view}${matched ? " matched" : ""}`;
  const img = new Image();
  img.loading = "lazy";
  img.alt = `${VIEW_NAMES[view]} reference`;
  img.src = url;
  const lab = document.createElement("span");
  lab.textContent = VIEW_NAMES[view] + (matched ? " · match" : "");
  d.append(img, lab);
  return d;
}

function refGrid(r) {
  const refs = document.createElement("div");
  const views = Object.keys(r.reference_urls);
  refs.className = `refs n${views.length}`;
  views.forEach((v) => refs.appendChild(refImg(v, r.reference_urls[v], r.matched_view === v)));
  return refs;
}

function card(r) {
  const el = document.createElement("article");
  el.className = "card";
  el.tabIndex = 0;
  const p = Math.round(r.probability * 100);
  el.innerHTML = `
    <div class="card-head">
      <span class="rank">#${r.rank}</span>
      <span class="seed">Seed ${r.seed}</span>
      <span class="prob">${p} %</span>
    </div>
    <div class="bar" aria-hidden="true"><i style="width:${p}%"></i></div>`;
  el.appendChild(refGrid(r));
  const open = () => openModal(r);
  el.addEventListener("click", open);
  el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
  return el;
}

function openModal(r) {
  const skin = lastResult ? lastResult.item.name : "";
  $("modal-title").textContent = `${skin} · Seed ${r.seed} · ${pct(r.probability)} relative confidence`;
  const canvas = $("modal-query");
  const c = lastResult && lastResult.crop_used;
  const ctx = canvas.getContext("2d");
  if (c && preview.naturalWidth) {
    canvas.width = c.w;
    canvas.height = c.h;
    ctx.drawImage(preview, c.x, c.y, c.w, c.h, 0, 0, c.w, c.h);
  }
  const box = $("modal-refs");
  box.innerHTML = "";
  Object.keys(r.reference_urls).forEach((v) => box.appendChild(refImg(v, r.reference_urls[v], r.matched_view === v)));
  modal.showModal();
}

function currentCrop() {
  if (!cropper) return null;
  const d = cropper.getData(true);
  return d.width && d.height ? { x: d.x, y: d.y, w: d.width, h: d.height } : null;
}

// --- events ----------------------------------------------------------------
$("pick").addEventListener("click", (e) => { e.stopPropagation(); fileInput.click(); });
drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
fileInput.addEventListener("change", () => { handleFile(fileInput.files[0]); fileInput.value = ""; });
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
document.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])][0];
  if (f) handleFile(f);
});
againBtn.addEventListener("click", () => analyse(currentCrop()));
skinSelect.addEventListener("change", () => { if (currentFile) analyse(lastCrop); });
$("reset").addEventListener("click", () => {
  if (cropper) { cropper.destroy(); cropper = null; }
  currentFile = null; lastResult = null; lastCrop = null;
  work.hidden = true;
  showError("");
  fileInput.click();
});
loadItems();
