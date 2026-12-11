import "./styles.css";
import "./hand3d.js";
import { SignAuraModel } from "./model.js";
import { BanglaWordModel } from "./word-model.js";
import { BanglaImageCNN } from "./image-cnn.js";
import { BanglaWord14Model } from "./word14-onnx.js";
import { Bdsl49Model } from "./bdsl49-onnx.js";
import { Bdsl47Model } from "./bdsl47-onnx.js";
import { loadHandLandmarker, setMode, detectVideo, detectImage, normalizeLandmarks, CONNECTIONS } from "./vision.js";
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
let lang = "en";
const BN = "০১২৩৪৫৬৭৮৯", toBn = n => String(n).replace(/\d/g, d => BN[d]);
let outputLang = localStorage.getItem("sa-output-lang") || "bn";
const code = l => (outputLang === "bn" ? "শ্রেণি " + toBn(l) : "Class " + l);

/* ---------- language ---------- */
function applyLang() {
  $$("[data-en]").forEach(e => { e.innerHTML = e.dataset[lang] ?? e.dataset.en; });
  document.documentElement.lang = lang; $("#lang").textContent = lang === "en" ? "বাং" : "EN";
  $("#sent").dataset.ph = lang === "en" ? "Add detected codes here…" : "এখানে কোড যোগ হবে…";
  renderSent(); renderHist(); if (lastPred) showPred(lastPred); if (lastWordPred) showWord(lastWordPred);
}
$("#lang").onclick = () => { lang = lang === "en" ? "bn" : "en"; applyLang(); };
$("#outputLang").value = outputLang;
$("#outputLang").onchange = e => { outputLang = e.target.value; localStorage.setItem("sa-output-lang", outputLang); renderSent(); renderHist(); if (lastPred) showPred(lastPred); if (lastWordPred) showWord(lastWordPred); };

/* ---------- reels feed: dots, progress, reveal ---------- */
const feed = $("#feed"), secs = $$("section");
secs.forEach(() => $("#dots").appendChild(document.createElement("i")));
let cur = 0;
function mark() { cur = Math.round(feed.scrollTop / feed.clientHeight); $$("#dots i").forEach((d, k) => d.classList.toggle("on", k === Math.min(cur, secs.length - 1))); $("#prog").style.transform = `scaleX(${feed.scrollTop / Math.max(1, feed.scrollHeight - feed.clientHeight)})`; }
feed.addEventListener("scroll", mark, { passive: true }); mark();
let counter;
const io = new IntersectionObserver(es => es.forEach(e => {
  if (e.isIntersecting) { e.target.classList.add("in"); if (e.target.id === "s-model") count(); }
  else if (e.target.id !== "s-studio") e.target.classList.remove("in");
}), { root: feed, threshold: .3 });
secs.forEach(s => io.observe(s));
 function count() { clearInterval(counter); let v = 0; counter = setInterval(() => { v = Math.min(85.23, v + 1.8); $("#acc").textContent = v.toFixed(2); if (v >= 85.23) clearInterval(counter); }, 22); }
const goTo = i => secs[Math.max(0, Math.min(secs.length - 1, i))].scrollIntoView({ behavior: "smooth" });
$("#next").onclick = () => goTo(cur >= secs.length - 1 ? 0 : cur + 1);
$("#go-studio").onclick = () => goTo(1);
addEventListener("keydown", e => { if (/INPUT|TEXTAREA/.test(document.activeElement.tagName)) return; if (e.key === "ArrowDown" || e.key === "PageDown") { e.preventDefault(); goTo(cur + 1); } if (e.key === "ArrowUp" || e.key === "PageUp") { e.preventDefault(); goTo(cur - 1); } });

/* ---------- tiles ---------- */
$$(".tile").forEach(t => t.addEventListener("click", e => { if (t.classList.contains("open") && e.target.closest(".more")) return; $$(".tile").forEach(o => o !== t && o.classList.remove("open")); t.classList.toggle("open"); }));

/* ---------- state ---------- */
const view = $("#view"), ov = $("#ov"), octx = ov.getContext("2d"), msg = $("#msg");
let model = null, wordModel = null, stream = null, raf = 0, live = false, lastPred = null, lastWordPred = null, threshold = .6, last = 0, busy = false, ring = [], wordRing = [];
const say = t => msg.textContent = t;
SignAuraModel.load().then(m => { model = m; say("Model ready."); }).catch(() => say("Model files not found in /models. Landmarks will work; add the .bin/.json to see class codes (see README)."));
const wordModelReady = BanglaWordModel.load().then(m => { wordModel = m; return m; }).catch(() => null);
let imageModel = null;
const imageModelReady = BanglaImageCNN.load().then(m => { imageModel = m; return m; }).catch(() => null);
let word14Model = null;
let word14ModelError = null;
const word14ModelReady = BanglaWord14Model.load().then(m => { word14Model = m; return m; }).catch(e => { word14ModelError = e; return null; });
let bdsl49Model = null;
let bdsl49ModelError = null;
const bdsl49ModelReady = Bdsl49Model.load().then(m => { bdsl49Model = m; return m; }).catch(e => { bdsl49ModelError = e; return null; });
let bdsl47Model = null;
let bdsl47ModelError = null;
const bdsl47ModelReady = Bdsl47Model.load().then(m => { bdsl47Model = m; return m; }).catch(e => { bdsl47ModelError = e; return null; });
const errorText = e => e?.message || String(e || "unknown error");

function fit(w, h) { view.style.setProperty("--ar", `${w}/${h}`); view.style.setProperty("--arn", w / h); ov.width = w; ov.height = h; }
function cropToHand(source, landmarks) {
  if (!landmarks?.length) return null;
  const w = source.width, h = source.height;
  const xs = landmarks.map(p => p.x * w), ys = landmarks.map(p => p.y * h);
  const minX = Math.max(0, Math.min(...xs)), maxX = Math.min(w, Math.max(...xs));
  const minY = Math.max(0, Math.min(...ys)), maxY = Math.min(h, Math.max(...ys));
  const pad = Math.max(maxX - minX, maxY - minY) * .28;
  const side = Math.min(Math.max(maxX - minX, maxY - minY) + pad * 2, Math.max(w, h));
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  const sx = Math.max(0, Math.min(w - side, cx - side / 2)), sy = Math.max(0, Math.min(h - side, cy - side / 2));
  const cv = document.createElement("canvas"); cv.width = Math.round(side); cv.height = Math.round(side);
  cv.getContext("2d").drawImage(source, sx, sy, side, side, 0, 0, cv.width, cv.height);
  return cv;
}
function clearMedia() {
  cancelAnimationFrame(raf); live = false; ring = []; wordRing = []; lastWordPred = null; showWord(null);
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  $$("#view video,#view img").forEach(e => e.remove()); octx.clearRect(0, 0, ov.width, ov.height);
  view.classList.remove("live", "mirror"); $("#ph").style.display = ""; view.style.removeProperty("--ar"); view.style.removeProperty("--arn");
}
function draw(L) {
  octx.clearRect(0, 0, ov.width, ov.height); if (!L) return;
  const w = ov.width, h = ov.height, css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  octx.lineWidth = Math.max(2, w / 300); octx.strokeStyle = css("--a"); octx.shadowColor = css("--a"); octx.shadowBlur = 10;
  CONNECTIONS.forEach(([a, b]) => { octx.beginPath(); octx.moveTo(L[a].x * w, L[a].y * h); octx.lineTo(L[b].x * w, L[b].y * h); octx.stroke(); });
  octx.fillStyle = css("--c"); L.forEach(p => { octx.beginPath(); octx.arc(p.x * w, p.y * h, Math.max(3, w / 190), 0, 7); octx.fill(); }); octx.shadowBlur = 0;
}

/* ---------- prediction UI ---------- */
function showPred(p) {
  if (!p) { $("#code").textContent = "—"; $("#cf").style.width = "0"; $("#top3").innerHTML = ""; return; }
  const ok = p.confidence >= threshold;
  $("#code").textContent = ok ? (outputLang === "bn" ? toBn(p.label) : p.label) : "?";
  $("#status").textContent = ok ? code(p.label) : (lang === "bn" ? "আবার চেষ্টা করো (কনফিডেন্স কম)" : "Try again (low confidence)");
  $("#cf").style.width = (p.confidence * 100).toFixed(0) + "%";
  const idx = [...p.probabilities.keys()].sort((a, b) => p.probabilities[b] - p.probabilities[a]).slice(0, 3);
  $("#top3").innerHTML = idx.map(i => `<span>${outputLang === "bn" ? toBn(model.classes[i]) : model.classes[i]} · ${(p.probabilities[i] * 100).toFixed(0)}%</span>`).join("");
}
function showWord(p) {
  if (!p) { $("#meaning").textContent = "—"; $("#meaningMeta").textContent = lang === "bn" ? "ছবির sign/letter match-এর অপেক্ষায়" : "Image sign/letter match awaits"; return; }
  const candidate = p.imageCandidate, best = candidate ? Boolean(p.imageBestMatch) : false, ok = candidate ? best : p.confidence >= threshold;
  $("#meaning").textContent = ok ? (outputLang === "bn" ? p.bn : p.en) : (lang === "bn" ? "আবার চেষ্টা করো" : "Try again");
  const near = !best && p.closest ? (lang === "bn" ? ` · কাছাকাছি match: ${p.closest.bn || p.closest.en} (${(p.closest.confidence * 100).toFixed(0)}%)` : ` · closest supported match: ${p.closest.en || p.closest.bn} (${(p.closest.confidence * 100).toFixed(0)}%)`) : "";
  const warning = candidate && !best ? (lang === "bn" ? " · নিশ্চিত নয়, পরিষ্কার ছবি দিন" : " · not sure, try a clearer photo") : best && !ok ? (lang === "bn" ? " · কম confidence, পরিষ্কার ছবি দিন" : " · low confidence, try a clearer photo") : "";
  $("#meaningMeta").textContent = `${outputLang === "bn" ? "বাংলা" : "English"} · ${(p.confidence * 100).toFixed(0)}% · ${p.modelName || "local image model"}${warning}${near}`;
  if (candidate) {
    $("#code").textContent = best ? (outputLang === "bn" ? p.bn : p.en) : "?";
    $("#status").textContent = best ? (lang === "bn" ? "ছবির word match" : "Image word match") : (lang === "bn" ? "নিশ্চিত word match পাওয়া যায়নি" : "No verified word match");
  }
}
function infer(L) {
  if (!model) { $("#status").textContent = lang === "bn" ? "হাত পাওয়া গেছে (model ফাইল নেই)" : "Hand found (model files missing)"; return null; }
  const p = model.predict(normalizeLandmarks(L)); ring.push(p); if (ring.length > 6) ring.shift();
  const avg = new Float32Array(p.probabilities.length); ring.forEach(r => r.probabilities.forEach((v, i) => avg[i] += v / ring.length));
  let i = 0; avg.forEach((v, k) => { if (v > avg[i]) i = k; });
  lastPred = { index: i, label: model.classes[i], confidence: avg[i], probabilities: avg }; showPred(lastPred); return lastPred;
}
function inferWord(L, source = "live") {
  if (!wordModel) return null;
  const p = wordModel.predict(normalizeLandmarks(L)); wordRing.push(p.probabilities); if (wordRing.length > 8) wordRing.shift();
  const avg = new Float32Array(p.probabilities.length); wordRing.forEach(r => r.forEach((v, i) => avg[i] += v / wordRing.length));
  lastWordPred = wordModel.fromProbabilities(avg); lastWordPred.imageBestMatch = source === "image"; showWord(lastWordPred); return lastWordPred;
}

/* ---------- live camera ---------- */
$("#cam").onclick = async () => {
  clearMedia();
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("camera needs HTTPS or localhost");
    say("Loading hand model…"); const lm = await setMode("VIDEO");
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 960 } }, audio: false });
    const v = document.createElement("video"); v.srcObject = stream; v.muted = true; v.playsInline = true; await v.play();
    fit(v.videoWidth || 640, v.videoHeight || 480); view.prepend(v); view.classList.add("live", "mirror"); $("#ph").style.display = "none"; live = true;
    say("Live. Frames stay on your device."); $("#status").textContent = lang === "bn" ? "হাতের অপেক্ষায়" : "Waiting for a hand";
    const loop = () => { if (!live) return; const now = performance.now();
      if (v.readyState >= 2 && now - last > 80) { last = now; const L = detectVideo(lm, v, now); draw(L); if (L) { infer(L); inferWord(L); } else { ring = []; wordRing = []; $("#status").textContent = lang === "bn" ? "ফ্রেমে একটি হাত রাখো" : "Hold one hand inside the frame"; } }
      raf = requestAnimationFrame(loop); }; loop();
  } catch (e) { clearMedia(); say("Camera error: " + e.message); }
};
$("#stop").onclick = () => { clearMedia(); showPred(null); say("Stopped."); };

/* ---------- snapshot / gallery photo ---------- */
async function analyseCanvas(cv) {
  lastPred = null; showPred(null);
  fit(cv.width, cv.height);
  ring = []; wordRing = [];
  let closest = null;
  const keepClosest = p => { if (p && (!closest || p.confidence > closest.confidence)) closest = p; return p; };
  if (word14Model) {
    const p = keepClosest(await word14Model.predictCanvas(cv));
    if (p.accepted) { p.imageBestMatch = true; lastWordPred = p; showWord(p); return p; }
  }
  if (!word14Model && word14ModelError) {
    say(`Word CNN unavailable: ${errorText(word14ModelError)}`);
  }
  // RSBdSL38 is the broader 38-class still-image head. It must still run
  // after the word/sign heads abstain, even when those models loaded, but its
  // result is accepted only with a conservative confidence + margin guard.
  if (imageModel) {
    const p = keepClosest(await imageModel.predictCanvas(cv));
    if (p.accepted) { p.imageBestMatch = true; lastWordPred = p; showWord(p); return p; }
  }
  if (bdsl49Model) {
    const p = keepClosest(await bdsl49Model.predictCanvas(cv));
    if (p.accepted) {
      p.en = p.description || p.en;
      p.imageBestMatch = true;
      lastWordPred = p; showWord(p); return p;
    }
  }
  if (bdsl47Model) {
    const p = keepClosest(await bdsl47Model.predictCanvas(cv));
    if (p.accepted) {
      p.imageBestMatch = true;
      lastWordPred = p; showWord(p); return p;
    }
  }
  if (!word14Model && !bdsl49Model && !bdsl47Model && (word14ModelError || bdsl49ModelError || bdsl47ModelError)) {
    say(`Image CNN unavailable: ${errorText(word14ModelError || bdsl49ModelError || bdsl47ModelError)}`);
  }
  // Image CNNs do not need MediaPipe. Only load the hand detector for the
  // optional landmark fallback after both guarded image heads abstain.
  let L = null;
  try {
    const lm = await setMode("IMAGE");
    L = detectImage(lm, cv);
    draw(L);
  } catch (e) {
    say(`Hand detector unavailable; image CNN result only (${errorText(e)})`);
  }
  if (!L) {
    lastWordPred = { imageCandidate: true, imageBestMatch: false, confidence: 0, closest, modelName: "guarded image models" };
    showWord(lastWordPred);
    return lastWordPred;
  }
  // The image CNNs were trained on hand-focused stills. If the original
  // photo contains a lot of background, use detected landmarks to make a
  // second, hand-focused CNN pass before falling back to landmark classes.
  const handCv = cropToHand(cv, L);
  if (handCv && word14Model) {
    const p = await word14Model.predictCanvas(handCv);
    if (p.accepted) { p.imageBestMatch = true; p.modelName += " · landmark hand crop"; lastWordPred = p; showWord(p); return p; }
  }
  if (handCv && bdsl49Model) {
    const p = await bdsl49Model.predictCanvas(handCv);
    if (p.accepted) { p.en = p.description || p.en; p.imageBestMatch = true; p.modelName += " · landmark hand crop"; lastWordPred = p; showWord(p); return p; }
  }
  if (handCv && bdsl47Model) {
    const p = await bdsl47Model.predictCanvas(handCv);
    if (p.accepted) { p.imageBestMatch = true; p.modelName += " · landmark hand crop"; lastWordPred = p; showWord(p); return p; }
  }
  return inferWord(L, "image");
}
$("#snap").onclick = async () => {
  const v = $("#view video"); if (!v || !live) return say("Start the live camera first.");
  const cv = document.createElement("canvas"); cv.width = v.videoWidth; cv.height = v.videoHeight; cv.getContext("2d").drawImage(v, 0, 0);
  live = false; cancelAnimationFrame(raf); await analyseCanvas(cv).catch(e => say(e.message));
  const img = new Image(); img.src = cv.toDataURL("image/jpeg", .9); view.prepend(img); v.pause(); say("Snapshot analysed locally.");
};
$("#img").onchange = async e => {
  const f = e.target.files[0]; if (!f) return; clearMedia(); say("Loading photo…");
  const img = new Image(); img.src = URL.createObjectURL(f);
  try { await img.decode(); } catch { lastWordPred = { imageCandidate: true, imageBestMatch: false, confidence: 0, modelName: "image loader" }; showWord(lastWordPred); say("Could not read this image. Please choose a valid JPG or PNG."); e.target.value = ""; return; }
  if (!img.naturalWidth || !img.naturalHeight) { lastWordPred = { imageCandidate: true, imageBestMatch: false, confidence: 0, modelName: "image loader" }; showWord(lastWordPred); say("Could not read this image. Please choose a valid JPG or PNG."); e.target.value = ""; return; }
  const k = Math.min(1, 1280 / Math.max(img.naturalWidth, img.naturalHeight)), cv = document.createElement("canvas");
  cv.width = Math.round(img.naturalWidth * k); cv.height = Math.round(img.naturalHeight * k); cv.getContext("2d").drawImage(img, 0, 0, cv.width, cv.height);
  fit(cv.width, cv.height); view.prepend(img); $("#ph").style.display = "none";
  try { await word14ModelReady; await bdsl49ModelReady; await bdsl47ModelReady; await imageModelReady; await wordModelReady; await analyseCanvas(cv); if (!word14ModelError && !bdsl49ModelError && !bdsl47ModelError) say("Photo analysed locally: " + f.name); } catch (er) { lastWordPred = { imageCandidate: true, imageBestMatch: false, confidence: 0, modelName: "image analysis" }; showWord(lastWordPred); say("Could not analyse this image: " + errorText(er)); } e.target.value = "";
};

/* ---------- sentence, speak, copy, history ---------- */
let sent = [], hist = [];
try { hist = JSON.parse(localStorage.getItem("sa-hist") || "[]"); } catch {}
const okPred = () => lastPred && lastPred.confidence >= threshold;
const okWord = () => lastWordPred && (lastWordPred.imageCandidate ? Boolean(lastWordPred.imageBestMatch) : lastWordPred.confidence >= threshold);
function renderSent() { $("#sent").innerHTML = sent.map(l => `<span>${outputLang === "bn" ? toBn(l) : l}</span>`).join(""); }
function renderHist() { $("#hist").innerHTML = hist.slice(0, 20).map(h => `<li><b>${code(h.l)}</b><span>${(h.c * 100).toFixed(0)}% · ${new Date(h.t).toLocaleTimeString()}</span></li>`).join("") || `<li>${lang === "bn" ? "এখনো কিছু সেভ হয়নি" : "Nothing saved yet"}</li>`; }
const txt = () => sent.map(l => outputLang === "bn" ? toBn(l) : l).join(" ");
$("#add").onclick = () => { const word = okWord() ? (outputLang === "bn" ? lastWordPred.bn : lastWordPred.en) : okPred() ? code(lastPred.label) : null; if (!word) return say("No confident prediction to add."); sent.push(word); renderSent(); };
$("#sav").onclick = () => { if (!okPred()) return say("No confident prediction to save."); hist.unshift({ l: lastPred.label, c: lastPred.confidence, t: Date.now() }); try { localStorage.setItem("sa-hist", JSON.stringify(hist.slice(0, 50))); } catch {} renderHist(); say("Saved to history."); };
$("#hclr").onclick = () => { hist = []; try { localStorage.removeItem("sa-hist"); } catch {} renderHist(); };
const speak = s => { if (!s || !window.speechSynthesis) return say("Speech not supported here."); const u = new SpeechSynthesisUtterance(s); u.lang = "bn-BD"; speechSynthesis.cancel(); speechSynthesis.speak(u); };
$("#spk").onclick = () => speak(okWord() ? (outputLang === "bn" ? lastWordPred.bn : lastWordPred.en) : okPred() ? code(lastPred.label) : txt());
$("#sp2").onclick = () => speak(txt());
$("#cpy").onclick = async () => { const s = txt() || (okWord() ? (outputLang === "bn" ? lastWordPred.bn : lastWordPred.en) : okPred() ? code(lastPred.label) : ""); if (!s) return say("Nothing to copy."); try { await navigator.clipboard.writeText(s); say("Copied."); } catch { say("Copy blocked by the browser."); } };
$("#bk").onclick = () => { sent.pop(); renderSent(); }; $("#clr").onclick = () => { sent = []; renderSent(); };
$("#thr").oninput = e => { threshold = e.target.value / 100; $("#thrv").textContent = e.target.value; if (lastPred) showPred(lastPred); if (lastWordPred) showWord(lastWordPred); };

/* ---------- practice mode ---------- */
let target = null;
$("#pnew").onclick = () => { if (!model) return $("#pmsg").textContent = "Model files needed for practice mode."; target = model.classes[Math.floor(Math.random() * model.classes.length)]; $("#target").textContent = lang === "bn" ? toBn(target) : target; $("#pmsg").textContent = lang === "bn" ? "ক্যামেরা চালু করে ইশারা করো" : "Start the camera and sign it"; };
setInterval(() => { if (target !== null && live && okPred() && lastPred.label === target) { $("#pmsg").textContent = "✅ Match!"; target = null; } }, 400);

applyLang(); renderHist();
// Warm up is optional. Gallery CNN inference does not depend on MediaPipe;
// a CDN/model failure must never block photo analysis or become an opaque error.
loadHandLandmarker().catch(e => { console.warn("Hand detector warm-up skipped:", errorText(e)); });
