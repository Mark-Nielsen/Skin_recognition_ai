"use strict";
// Seed-finder frontend: upload → /api/predict → resultatkort. Ingen frameworks.

const MAX_MB = 15;
const OK_EXT = [".jpg", ".jpeg", ".png"];
const OK_MIME = ["image/jpeg", "image/png"];
const VIEW_NAMES = { front: "Front", back: "Back", top: "Top" };

const $ = (id) => document.getElementById(id);
const drop = $("drop"), fileInput = $("file"), errBox = $("error"), work = $("work");
const preview = $("preview"), againBtn = $("again"), loading = $("loading"), lowconf = $("lowconf");
const cards = $("cards"), meta = $("meta"), modal = $("modal");

let currentFile = null, cropper = null, lastResult = null, busy = false;

function showError(msg) {
  errBox.textContent = msg;
  errBox.hidden = !msg;
}

function validateFile(f) {
  const name = (f.name || "").toLowerCase();
  const extOk = OK_EXT.some((e) => name.endsWith(e));
  const mimeOk = !f.type || OK_MIME.includes(f.type);
  if (!extOk || !mimeOk) return "Filtypen er ikke tilladt. Upload et billede i formatet .jpg, .jpeg eller .png.";
  if (f.size > MAX_MB * 1024 * 1024) return `Filen er for stor. Den maksimale størrelse er ${MAX_MB} MB.`;
  if (f.size === 0) return "Filen er tom.";
  return null;
}

function handleFile(f) {
  if (!f || busy) return;
  const problem = validateFile(f);
  if (problem) { showError(problem); return; }
  showError("");
  currentFile = f;
  if (cropper) { cropper.destroy(); cropper = null; }
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(f);
  work.hidden = false;
  cards.innerHTML = "";
  meta.textContent = "";
  lowconf.hidden = true;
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
  loading.hidden = false;
  showError("");
  const fd = new FormData();
  fd.append("file", currentFile, currentFile.name);
  if (crop) fd.append("crop", JSON.stringify(crop));
  try {
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    let data = null;
    try { data = await res.json(); } catch { /* ikke-JSON svar */ }
    if (!res.ok) throw new Error((data && data.error) || `Serverfejl (${res.status}). Prøv igen.`);
    lastResult = data;
    render(data);
  } catch (e) {
    showError(e.message === "Failed to fetch" ? "Kunne ikke kontakte serveren." : e.message);
  } finally {
    busy = false;
    loading.hidden = true;
    againBtn.disabled = !currentFile;
  }
}

function render(data) {
  const c = data.crop_used;
  if (cropper && c && c.w > 0) {
    cropper.crop();
    cropper.setData({ x: c.x, y: c.y, width: c.w, height: c.h });
  }
  lowconf.hidden = !data.low_confidence;
  cards.innerHTML = "";
  data.results.forEach((r) => cards.appendChild(card(r)));
  const t = data.timing_ms || {};
  meta.textContent = `${data.auto_crop ? "Våbnet blev fundet automatisk." : "Hele billedet / din beskæring blev brugt."} `
    + `Tid: ${Math.round(t.total || 0)} ms. Sikkerheden er relativ mellem de bedste kandidater.`;
}

function refImg(view, url, matched) {
  const d = document.createElement("div");
  d.className = `ref ${view}${matched ? " matched" : ""}`;
  const img = new Image();
  img.loading = "lazy";
  img.alt = `${VIEW_NAMES[view]}-reference`;
  img.src = url;
  const lab = document.createElement("span");
  lab.textContent = VIEW_NAMES[view] + (matched ? " · match" : "");
  d.append(img, lab);
  return d;
}

function card(r) {
  const el = document.createElement("article");
  el.className = "card";
  el.tabIndex = 0;
  const pct = Math.round(r.probability * 100);
  el.innerHTML = `
    <div class="card-head">
      <span class="rank">#${r.rank}</span>
      <span class="seed">Seed ${r.seed}</span>
      <span class="prob">${pct} %</span>
    </div>
    <div class="bar" aria-hidden="true"><i style="width:${pct}%"></i></div>`;
  const refs = document.createElement("div");
  refs.className = "refs";
  ["front", "back", "top"].forEach((v) => refs.appendChild(refImg(v, r.reference_urls[v], r.matched_view === v)));
  el.appendChild(refs);
  const open = () => openModal(r);
  el.addEventListener("click", open);
  el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
  return el;
}

function openModal(r) {
  $("modal-title").textContent = `Seed ${r.seed} · ${Math.round(r.probability * 100)} % relativ sikkerhed`;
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
  ["front", "back", "top"].forEach((v) => box.appendChild(refImg(v, r.reference_urls[v], r.matched_view === v)));
  modal.showModal();
}

// --- hændelser -------------------------------------------------------------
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
againBtn.addEventListener("click", () => {
  if (!cropper) return;
  const d = cropper.getData(true);
  if (!d.width || !d.height) { analyse(null); return; }
  analyse({ x: d.x, y: d.y, w: d.width, h: d.height });
});
$("reset").addEventListener("click", () => {
  if (cropper) { cropper.destroy(); cropper = null; }
  currentFile = null; lastResult = null;
  work.hidden = true;
  showError("");
  fileInput.click();
});
