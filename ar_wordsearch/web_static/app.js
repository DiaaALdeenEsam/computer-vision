// AR Word Search - web page.
// The browser only captures and shows; all vision runs in Python (ar_wordsearch/web.py):
// one JPEG frame is sent at a time, the answer is the frame with the AR lines + the info.
"use strict";

const $ = (s) => document.querySelector(s);
const MAX_W = 1280;            // frames are sent at <= 1280 px wide (project: 1280x720)
const VIEWS_EVERY_MS = 300;    // filter views: at most ~3 per second (they cost time)

const S = {
  sid: null, cfg: null,
  mode: "idle",                // idle | image | video | camera
  running: false, paused: false, loopId: 0,
  stream: null, camRec: null, camChunks: [],
  outRec: null, outChunks: [],
  lastViewsAt: 0, lastImageFile: null, lastFrameBlob: null,
  sourceName: "", video: null, videoBlob: null,
  clock: { t0: 0, pausedAt: 0, pausedTotal: 0 },   // real-time playback of uploaded videos
};

const STATUS_AR = { found: "موجودة", uncertain: "موجودة مع شك", not_found: "غير موجودة", pending: "بانتظار القراءة" };

// ------------------------------------------------------------------ helpers
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let toastTimer = null;
function toast(msg, err = false, ms = 3500) {
  const t = $("#toast");
  t.textContent = msg; t.className = "toast" + (err ? " err" : ""); t.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.hidden = true), ms);
}
function setConn(ok, text) {
  $("#conn").className = "conn " + (ok ? "ok" : "bad");
  $("#connText").textContent = text;
}
async function post(path, body, params = {}) {
  const q = new URLSearchParams({ sid: S.sid, ...params });
  const isJson = body !== undefined && !(body instanceof Blob);
  const r = await fetch(`${path}?${q}`, {
    method: "POST",
    headers: isJson ? { "Content-Type": "application/json" } : {},
    body: isJson ? JSON.stringify(body) : body,
  });
  const data = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok || data.error) throw new Error(data.error || `HTTP ${r.status}`);
  setConn(true, "متصل بالخادم");
  return data;
}
const settings = (obj) => post("/api/settings", obj);

function canvasBlob(canvas, type = "image/jpeg", q = 0.85) {
  return new Promise((res) => canvas.toBlob(res, type, q));
}
// draw a video element into the work canvas (<= MAX_W wide) and return a blob
async function grab(el, type = "image/jpeg", maxW = MAX_W) {
  const w0 = el.videoWidth, h0 = el.videoHeight;
  if (!w0 || !h0) return null;
  const k = Math.min(1, maxW / w0);
  const c = $("#work");
  c.width = Math.round(w0 * k); c.height = Math.round(h0 * k);
  c.getContext("2d").drawImage(el, 0, 0, c.width, c.height);
  return canvasBlob(c, type, 0.85);
}
function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
const stamp = () => new Date().toISOString().replace(/[-:]/g, "").replace("T", "_").slice(0, 15);
function pickMime() {
  for (const m of ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"])
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(m)) return m;
  return "";
}
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ------------------------------------------------------------------ show results
async function showFrame(dataUrl) {
  const img = new Image();
  img.src = dataUrl;
  await img.decode();
  const c = $("#out");
  if (c.width !== img.width || c.height !== img.height) { c.width = img.width; c.height = img.height; }
  c.getContext("2d").drawImage(img, 0, 0);
  $("#placeholder").hidden = true;
}

function render(res, rtt) {
  // state + FPS
  const st = $("#state");
  st.textContent = res.state; st.style.color = res.state_color;
  for (const el of document.querySelectorAll("#states span")) {
    const on = el.dataset.s === res.state;
    el.classList.toggle("on", on); el.style.background = on ? res.state_color : "";
  }
  const fps = $("#fps");
  fps.textContent = res.fps > 0 ? `${res.fps.toFixed(1)} FPS` : "— FPS";   // a still image has no FPS
  fps.className = "fps " + (res.fps >= 15 ? "ok" : res.fps > 0 ? "bad" : "");

  const g = res.grid, sol = res.solution;
  const kv = [
    ["الدقة", `${res.resolution[0]}×${res.resolution[1]}`],
    ["الشبكة", g ? `${g.rows}×${g.cols}` : "—"],
    ["زمن الخادم", `${res.server_ms} ms`],
    ["ذهاب وإياب", rtt ? `${rtt.toFixed(0)} ms` : "—"],
    ["Frames", res.frames],
    ["Full detection", `${res.full_detection_pct}%`],
    ["Votes", res.votes + (res.voted ? " (+1)" : "")],
    ["Reprojection", `${res.reproj_px} px`],
    ["السرعة", `${res.speed_px} px/frame`],
    ["Edge blur", res.blur === null ? "—" : res.blur],
    ["خلايا مغطاة", res.occluded],
    ["Overlay rebuilds", res.overlay_rebuilds],
  ];
  if (res.search_to_track_s !== null) kv.push(["SEARCH→TRACK", `${res.search_to_track_s} s`]);
  if (sol) kv.push(["Mean confidence", sol.mean_confidence]);
  $("#kv").innerHTML = kv.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("");

  // words
  $("#foundCount").textContent = sol ? `${sol.found}/${sol.total}` : `${res.words.length} كلمة`;
  $("#wordsList").innerHTML = res.words.map((w) => {
    const where = w.start ? `(${w.start[0]},${w.start[1]}) ${w.direction}${w.count > 1 ? ` ×${w.count}` : ""}` : "";
    const subs = w.substitutions && w.substitutions.length
      ? ` title="${esc(w.substitutions.map((s) => `(${s[0]},${s[1]}) ${s[2]}→${s[3]}`).join(", "))}"` : "";
    return `<li class="${w.status}"${subs}><span class="chip" style="background:${w.color}"></span>` +
      `<span class="w">${esc(w.word)}</span><span class="st ${w.status}">${STATUS_AR[w.status]}</span>` +
      `<span class="where">${esc(where)}</span></li>`;
  }).join("") || `<li class="muted">لا توجد كلمات: أضفها من «قائمة الكلمات»</li>`;

  // letters
  if (sol) {
    $("#orient").textContent = `(rotation ${sol.orientation_deg}°)`;
    const unc = new Set(sol.uncertain_cells.map(([r, c]) => `${r},${c}`));
    $("#letters").innerHTML = "<table>" + sol.letters.map((row, r) =>
      "<tr>" + [...row].map((ch, c) => `<td class="${unc.has(`${r},${c}`) ? "u" : ""}">${esc(ch)}</td>`).join("") + "</tr>"
    ).join("") + "</table>";
    $("#letters").classList.remove("muted", "small");
    $("#lowConf").innerHTML = sol.low_confidence.map((x) =>
      `<li>(${x.cell[0]},${x.cell[1]}) <b>${esc(x.letter)}</b> ${x.confidence} — ` +
      x.top3.map(([L, s]) => `${esc(L)} ${s}`).join(", ") + "</li>").join("");
  } else if (res.state !== "TRACK" && res.state !== "LOST") {
    $("#orient").textContent = "";
    $("#letters").innerHTML = "تظهر بعد القراءة (READ → TRACK)";
    $("#letters").classList.add("muted", "small");
    $("#lowConf").innerHTML = "";
  }

  // stage times
  const stages = Object.entries(res.stages_ms);
  const max = Math.max(1, ...stages.map(([, v]) => v));
  $("#stages").innerHTML = stages.map(([k, v]) =>
    `<div class="s"><span>${esc(k)}</span><span class="bar" style="width:${(100 * v / max).toFixed(1)}%"></span>` +
    `<span class="n">${v.toFixed(2)}</span></div>`).join("");
  $("#events").innerHTML = res.events.map((e) => `<li>${esc(e)}</li>`).join("");

  if (res.views) renderViews(res.views, res.grid_views || []);
}

function renderViews(views, gridViews) {
  $("#views").innerHTML = views.map((v) => {
    const m = [`${v.ms} ms`];
    if (v.sharpness !== undefined) m.push(`sharpness ${v.sharpness}`);
    if (v.psnr !== undefined) m.push(`PSNR ${v.psnr} dB`);
    if (v.ink_pct !== undefined) m.push(`ink ${v.ink_pct}%`);
    const used = v.note === "used";
    return `<figure class="view${used ? " used" : ""}"><img src="${v.img}" alt="">` +
      `<figcaption class="cap"><div class="t"><span>${esc(v.title)}</span>` +
      (used ? `<span class="tag">المستخدم</span>` : v.note ? `<span class="muted">${esc(v.note)}</span>` : "") +
      `</div><div class="m">${m.join(" · ")}</div></figcaption></figure>`;
  }).join("");
  $("#gridViews").innerHTML = gridViews.length ? gridViews.map((v) =>
    `<figure class="view"><img src="${v.img}" alt=""><figcaption class="cap"><div class="t"><span>${esc(v.title)}</span></div></figcaption></figure>`
  ).join("") : `<div class="muted">تظهر عند إيجاد الشبكة</div>`;
}

// ------------------------------------------------------------------ sources
async function stopAll() {
  S.running = false; S.loopId++; S.paused = false;
  $("#pauseBtn").textContent = "إيقاف مؤقت";
  if (S.camRec && S.camRec.state !== "inactive") S.camRec.stop();
  if (S.stream) { S.stream.getTracks().forEach((t) => t.stop()); S.stream = null; }
  $("#camBtn").textContent = "تشغيل الكاميرا";
  $("#camBtn").classList.remove("on");
  $("#photoBtn").disabled = $("#recCamBtn").disabled = true;
  $("#pauseBtn").disabled = true;
  $("#progressWrap").hidden = true;
  S.mode = "idle";
}

async function newRun(name) {
  S.sourceName = name;
  $("#sourceName").textContent = name;
  await settings({ new_run: true, source: name });
}

async function openImage(blob, name) {
  await stopAll();
  S.mode = "image"; S.lastImageFile = blob;
  await newRun(name);
  $("#sourceName").textContent = `${name} — جارٍ التحليل…`;
  const t0 = performance.now();
  try {
    const res = await post("/api/image", blob, { views: $("#showViews").checked ? 1 : 0 });
    await showFrame(res.frame);
    render(res, performance.now() - t0);
    $("#sourceName").textContent = `${name} — صورة ثابتة (${res.state})`;
    if (res.state === "SEARCH") toast("لم يتم إيجاد شبكة في الصورة", true);
  } catch (e) { toast(e.message, true); }
}

async function openVideo(blob, name) {
  // decoded by OpenCV on the server: works for every codec OpenCV reads (mp4v, H.264, WebM ...)
  await stopAll();
  $("#sourceName").textContent = `${name} — جارٍ الرفع…`;
  const meta = await post("/api/video", blob, { name });
  S.mode = "video"; S.video = meta; S.videoBlob = blob; S.sourceName = name;
  const dur = meta.frames ? `, ${(meta.frames / meta.fps).toFixed(1)} s` : "";
  $("#sourceName").textContent = `${name} (${meta.width}×${meta.height}, ${meta.fps} fps${dur})`;
  $("#progressWrap").hidden = !meta.frames;
  $("#progress").style.width = "0";
  $("#pauseBtn").disabled = false;
  S.clock = { t0: performance.now(), pausedAt: 0, pausedTotal: 0 };
  start();
}
const videoTime = () => (performance.now() - S.clock.t0 - S.clock.pausedTotal) / 1000;

async function startCamera() {
  await stopAll();
  try {
    S.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
  } catch (e) {
    toast("تعذر فتح الكاميرا: " + e.message + " (افتح الصفحة على localhost، واسمح بالكاميرا)", true, 6000);
    return;
  }
  const v = $("#camVideo");
  v.srcObject = S.stream;
  await v.play();
  S.mode = "camera";
  const tr = S.stream.getVideoTracks()[0].getSettings();
  await newRun(`الكاميرا (${tr.width || v.videoWidth}×${tr.height || v.videoHeight}${tr.frameRate ? `, ${Math.round(tr.frameRate)} fps` : ""})`);
  $("#camBtn").textContent = "إيقاف الكاميرا";
  $("#camBtn").classList.add("on");
  $("#photoBtn").disabled = $("#recCamBtn").disabled = false;
  $("#pauseBtn").disabled = false;
  start();
}

// ------------------------------------------------------------------ main loop
function start() {
  S.running = true;
  const id = ++S.loopId;
  loop(id).catch((e) => { toast(e.message, true); setConn(false, "خطأ في الخادم"); });
}

async function loop(id) {
  const live = () => S.running && S.loopId === id;
  const isVideo = S.mode === "video";
  const cam = $("#camVideo");

  while (live()) {
    if (S.paused) { await sleep(60); continue; }
    const now = performance.now();
    const wantViews = $("#showViews").checked && now - S.lastViewsAt > VIEWS_EVERY_MS;
    if (wantViews) S.lastViewsAt = now;
    let res;
    if (isVideo) {
      // every frame in order (like the terminal app on a file), or skip to the real time
      const p = { views: wantViews ? 1 : 0 };
      if (!$("#everyFrame").checked) p.t = videoTime().toFixed(3);
      res = await post("/api/video_next", undefined, p);
      if (res.end) break;
    } else {
      const blob = await grab(cam);
      if (!blob) { await sleep(30); continue; }
      S.lastFrameBlob = blob;
      res = await post("/api/frame", blob, { views: wantViews ? 1 : 0 });
    }
    if (!live()) break;
    await showFrame(res.frame);
    render(res, performance.now() - now);
    if (isVideo && res.total) $("#progress").style.width = `${(100 * res.index / res.total).toFixed(1)}%`;
  }
  if (S.loopId === id && isVideo) {
    S.running = false;
    $("#progress").style.width = "100%";
    $("#pauseBtn").disabled = true;
    toast("انتهى الفيديو. يمكنك حفظ تقرير الأداء.");
  }
}

// ------------------------------------------------------------------ captures
function addCapture(blob, kind, name) {
  $("#capturesCard").hidden = false;
  const url = URL.createObjectURL(blob);
  const div = document.createElement("div");
  div.className = "capture";
  div.innerHTML = (kind === "image" ? `<img src="${url}" alt="">` : `<video src="${url}" muted controls></video>`) +
    `<div class="cap"><span class="muted">${esc(name)}</span>` +
    `<button class="btn primary" data-a="run">تحليل</button>` +
    `<button class="btn" data-a="dl">تحميل</button>` +
    (kind === "image" ? `<button class="btn" data-a="snap" title="حفظ في مجلد snapshots على الخادم">snapshots/</button>` : "") +
    `</div>`;
  div.addEventListener("click", async (e) => {
    const a = e.target.dataset.a;
    if (a === "run") (kind === "image" ? openImage(blob, name) : openVideo(blob, name)).catch((err) => toast(err.message, true));
    if (a === "dl") download(blob, name);
    if (a === "snap") saveSnapshot(blob);
  });
  $("#captures").prepend(div);
}

async function takePhoto() {
  const blob = await grab($("#camVideo"), "image/png", 1e9);   // full camera resolution, lossless
  if (blob) { addCapture(blob, "image", `photo_${stamp()}.png`); toast("تم التقاط الصورة: اضغط «تحليل» لقراءتها كصورة ثابتة"); }
}

function toggleCamRecord() {
  const btn = $("#recCamBtn");
  if (S.camRec && S.camRec.state === "recording") { S.camRec.stop(); return; }
  if (!S.stream) return;
  const mime = pickMime();
  if (!mime) { toast("المتصفح لا يدعم MediaRecorder", true); return; }
  S.camChunks = [];
  S.camRec = new MediaRecorder(S.stream, { mimeType: mime });
  S.camRec.ondataavailable = (e) => e.data.size && S.camChunks.push(e.data);
  S.camRec.onstop = () => {
    btn.textContent = "تسجيل فيديو"; btn.classList.remove("on"); $("#recBadge").hidden = !(S.outRec && S.outRec.state === "recording");
    const blob = new Blob(S.camChunks, { type: mime.split(";")[0] });
    addCapture(blob, "video", `camera_${stamp()}.${mime.includes("mp4") ? "mp4" : "webm"}`);
    toast("تم حفظ التسجيل: اضغط «تحليل» لمعالجته Frame بـ Frame");
  };
  S.camRec.start(250);
  btn.textContent = "إيقاف التسجيل"; btn.classList.add("on"); $("#recBadge").hidden = false;
}

function toggleOutRecord() {
  const btn = $("#recOutBtn");
  if (S.outRec && S.outRec.state === "recording") { S.outRec.stop(); return; }
  const mime = pickMime();
  if (!mime) { toast("المتصفح لا يدعم MediaRecorder", true); return; }
  S.outChunks = [];
  S.outRec = new MediaRecorder($("#out").captureStream(30), { mimeType: mime });
  S.outRec.ondataavailable = (e) => e.data.size && S.outChunks.push(e.data);
  S.outRec.onstop = () => {
    btn.textContent = "تسجيل الخرج"; btn.classList.remove("on");
    $("#recBadge").hidden = !(S.camRec && S.camRec.state === "recording");
    download(new Blob(S.outChunks, { type: mime.split(";")[0] }), `ar_output_${stamp()}.${mime.includes("mp4") ? "mp4" : "webm"}`);
  };
  S.outRec.start(250);
  btn.textContent = "إيقاف تسجيل الخرج"; btn.classList.add("on"); $("#recBadge").hidden = false;
}

async function saveSnapshot(blob) {
  // the RAW frame (no overlay), like key 's' in the terminal app
  if (!blob) {
    if (S.mode === "camera") blob = await grab($("#camVideo"), "image/png", 1e9);
    else if (S.mode === "image") blob = S.lastImageFile;
    else {   // video: the raw frame currently shown is not kept; save the processed view instead
      blob = await canvasBlob($("#out"), "image/png");
      toast("ملاحظة: في الفيديو المرفوع يُحفظ الإطار المعروض (مع الخطوط)");
    }
  }
  if (!blob) { toast("لا يوجد Frame لحفظه", true); return; }
  try { const r = await post("/api/snapshot", blob); toast("حُفظ: " + r.path); }
  catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------ settings UI
function fillSelect(sel, items, value) {
  sel.innerHTML = items.map((x) => `<option value="${x}"${x === value ? " selected" : ""}>${x}</option>`).join("");
}
function cycle(sel) {
  sel.selectedIndex = (sel.selectedIndex + 1) % sel.options.length;
  sel.dispatchEvent(new Event("change"));
}
function wordsCount() {
  const n = $("#wordsText").value.split(/\r?\n/).map((s) => s.replace(/[^A-Za-z]/g, "")).filter((s) => s.length >= 2).length;
  $("#wordsCount").textContent = `(${n})`;
}
async function rerunStill() {
  // settings changed while looking at a still image: read it again with the new settings
  if (S.mode === "image" && S.lastImageFile) openImage(S.lastImageFile, S.sourceName);
}

async function init() {
  try {
    S.cfg = await (await fetch("/api/config")).json();
  } catch (e) { setConn(false, "الخادم غير متاح"); return; }
  S.sid = S.cfg.session;
  setConn(true, "متصل بالخادم");
  const d = S.cfg.defaults;
  fillSelect($("#denoise"), S.cfg.filters, d.denoise);
  fillSelect($("#threshold"), S.cfg.thresholds, d.threshold);
  fillSelect($("#degrade"), S.cfg.degrades, "none");
  $("#mirror").checked = d.mirror; $("#smooth").checked = d.smooth;
  $("#wordsText").value = S.cfg.words; wordsCount();

  for (const id of ["denoise", "threshold", "degrade"])
    $("#" + id).addEventListener("change", async (e) => { await settings({ [id]: e.target.value }); rerunStill(); });
  for (const id of ["mirror", "smooth", "debug"])
    $("#" + id).addEventListener("change", async (e) => { await settings({ [id]: e.target.checked }); rerunStill(); });

  $("#fileInput").addEventListener("change", (e) => {
    const f = e.target.files[0]; e.target.value = "";
    if (!f) return;
    if (f.type.startsWith("image/")) openImage(f, f.name);
    else openVideo(f, f.name).catch((err) => toast(err.message, true));
  });
  $("#camBtn").addEventListener("click", () => (S.mode === "camera" ? stopAll() : startCamera()));
  $("#photoBtn").addEventListener("click", takePhoto);
  $("#recCamBtn").addEventListener("click", toggleCamRecord);
  $("#recOutBtn").addEventListener("click", toggleOutRecord);
  $("#pauseBtn").addEventListener("click", togglePause);
  $("#rereadBtn").addEventListener("click", () => post("/api/action", undefined, { do: "reread" }).then(() => toast("إعادة القراءة")).catch((e) => toast(e.message, true)));
  $("#resetBtn").addEventListener("click", () => post("/api/action", undefined, { do: "reset" }).then(() => { toast("Reset → SEARCH"); rerunStill(); }).catch((e) => toast(e.message, true)));
  $("#snapBtn").addEventListener("click", () => saveSnapshot());
  $("#reportBtn").addEventListener("click", async () => {
    try { const r = await post("/api/report"); toast(`حُفظ التقرير: ${r.path} — FPS الوسيط ${r.report.fps.fps_median ?? "—"}`, false, 6000); }
    catch (e) { toast(e.message, true); }
  });
  $("#wordsText").addEventListener("input", wordsCount);
  $("#wordsFile").addEventListener("change", async (e) => {
    const f = e.target.files[0]; e.target.value = "";
    if (f) { $("#wordsText").value = await f.text(); wordsCount(); }
  });
  $("#wordsApply").addEventListener("click", async () => {
    try {
      const r = await settings({ words: $("#wordsText").value });
      toast(`${r.words.length} كلمة` + (r.duplicates.length ? ` (مكررة أُهملت: ${r.duplicates.join(", ")})` : ""));
      rerunStill();
    } catch (e) { toast(e.message, true); }
  });

  // same keys as the terminal app
  document.addEventListener("keydown", (e) => {
    if (e.target.matches("textarea, input, select") || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === " " || k === "p") { e.preventDefault(); togglePause(); }
    else if (k === "r") $("#rereadBtn").click();
    else if (k === "x") $("#resetBtn").click();
    else if (k === "s") $("#snapBtn").click();
    else if (k === "f") cycle($("#denoise"));
    else if (k === "t") cycle($("#threshold"));
    else if (k === "d" || k === "m") { const c = $(k === "d" ? "#debug" : "#mirror"); c.checked = !c.checked; c.dispatchEvent(new Event("change")); }
  });
}

function togglePause() {
  if (S.mode !== "camera" && S.mode !== "video") return;
  S.paused = !S.paused;
  $("#pauseBtn").textContent = S.paused ? "استئناف" : "إيقاف مؤقت";
  if (S.paused) S.clock.pausedAt = performance.now();               // the pause is not video time
  else if (S.clock.pausedAt) { S.clock.pausedTotal += performance.now() - S.clock.pausedAt; S.clock.pausedAt = 0; }
}

init();

// ------------------------------------------------------------------ B1: Arabic mode
let arabicOn = false;
async function sendArabic() {
  const obj = { arabic: arabicOn };
  if ($("#wordsAr").value.trim()) obj.words_ar = $("#wordsAr").value;
  const r = await settings(obj);
  if (!$("#wordsAr").value.trim()) $("#wordsAr").value = r.words_ar;
  toast(`${r.words.length} كلمة`);
  rerunStill();
}
$("#arabicBtn").addEventListener("click", async () => {
  arabicOn = !arabicOn;
  $("#arabicBtn").classList.toggle("primary", arabicOn);
  $("#arabicBtn").setAttribute("aria-pressed", arabicOn);
  $("#arabicBtn").textContent = arabicOn ? "العودة للإنكليزية" : "وضع العربية";
  $("#arabicSection").hidden = !arabicOn;
  document.body.classList.toggle("arabic", arabicOn);
  await sendArabic();
});
$("#wordsArApply").addEventListener("click", sendArabic);
$("#wordsArFile").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (f) $("#wordsAr").value = await f.text();
});

// ------------------------------------------------------------------ B2: free-path (Wasla) mode
let freeOn = false;
function showFree(on) {
  freeOn = on;
  $("#freeBtn").classList.toggle("primary", on);
  $("#freeBtn").setAttribute("aria-pressed", on);
  $("#freeBtn").textContent = on ? "إيقاف الكلمات المنعطفة" : "الكلمات المنعطفة (وصلة)";
  $("#nextPathBtn").hidden = !on;
}
$("#freeBtn").addEventListener("click", async () => {
  showFree(!freeOn);
  await settings({ free_path: freeOn });
  toast(freeOn ? "الكلمات المنعطفة: مفعّلة" : "الكلمات المنعطفة: متوقفة");
  rerunStill();
});
$("#nextPathBtn").addEventListener("click", async () => {
  await post("/api/action", undefined, { do: "next_path" });
  if (S.mode !== "image" || !S.lastImageFile) return;   // video / camera: the next frame shows it
  const t0 = performance.now();                           // still image: redraw without a new run
  const res = await post("/api/image", S.lastImageFile, { views: $("#showViews").checked ? 1 : 0 });
  await showFrame(res.frame);
  render(res, performance.now() - t0);
});
document.addEventListener("keydown", (e) => {
  if (e.target.matches("textarea, input, select") || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key.toLowerCase() === "n" && freeOn) $("#nextPathBtn").click();
});
// server started with --free-path: the button must show it
fetch("/api/config").then((r) => r.json()).then((c) => { if (c.defaults.free_path) showFree(true); });

$("#repair").addEventListener("change", async (e) => { await settings({ repair: e.target.checked }); rerunStill(); });
$("#autoFix").addEventListener("change", (e) => settings({ auto: e.target.checked }));
