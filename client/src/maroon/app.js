import "./styles.css";
import "./hand3d.js";
import { SignAuraModel } from "./model.js";
import { BanglaWordModel } from "./word-model.js";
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
function count() { clearInterval(counter); let v = 0; counter = setInterval(() => { v = Math.min(77.97, v + 1.8); $("#acc").textContent = v.toFixed(2); if (v >= 77.97) clearInterval(counter); }, 22); }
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
BanglaWordModel.load().then(m => { wordModel = m; }).catch(() => {});

function fit(w, h) { view.style.setProperty("--ar", `${w}/${h}`); view.style.setProperty("--arn", w / h); ov.width = w; ov.height = h; }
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
  if (!p) { $("#meaning").textContent = "—"; $("#meaningMeta").textContent = lang === "bn" ? "নির্ভরযোগ্য word match-এর অপেক্ষায়" : "Meaning awaits a confident word match"; return; }
  const ok = p.confidence >= threshold;
  $("#meaning").textContent = ok ? (outputLang === "bn" ? p.bn : p.en) : (lang === "bn" ? "আবার চেষ্টা করো" : "Try again");
  $("#meaningMeta").textContent = `${outputLang === "bn" ? "বাংলা" : "English"} · ${(p.confidence * 100).toFixed(0)}% · 51-word local model`;
}
function infer(L) {
  if (!model) { $("#status").textContent = lang === "bn" ? "হাত পাওয়া গেছে (model ফাইল নেই)" : "Hand found (model files missing)"; return null; }
  const p = model.predict(normalizeLandmarks(L)); ring.push(p); if (ring.length > 6) ring.shift();
  const avg = new Float32Array(p.probabilities.length); ring.forEach(r => r.probabilities.forEach((v, i) => avg[i] += v / ring.length));
  let i = 0; avg.forEach((v, k) => { if (v > avg[i]) i = k; });
  lastPred = { index: i, label: model.classes[i], confidence: avg[i], probabilities: avg }; showPred(lastPred); return lastPred;
}
function inferWord(L) {
  if (!wordModel) return null;
  const p = wordModel.predict(normalizeLandmarks(L)); wordRing.push(p.probabilities); if (wordRing.length > 8) wordRing.shift();
  const avg = new Float32Array(p.probabilities.length); wordRing.forEach(r => r.forEach((v, i) => avg[i] += v / wordRing.length));
  lastWordPred = wordModel.fromProbabilities(avg); showWord(lastWordPred); return lastWordPred;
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

/* ---------- snapshot / gallery photo / gallery video ---------- */
async function analyseCanvas(cv) {
  const lm = await setMode("IMAGE"); const L = detectImage(lm, cv);
  fit(cv.width, cv.height); draw(L);
  if (!L) { $("#status").textContent = lang === "bn" ? "কোনো হাত পাওয়া যায়নি" : "No hand detected"; return null; }
  ring = []; wordRing = []; const prediction = infer(L); inferWord(L); return prediction;
}
$("#snap").onclick = async () => {
  const v = $("#view video"); if (!v || !live) return say("Start the live camera first.");
  const cv = document.createElement("canvas"); cv.width = v.videoWidth; cv.height = v.videoHeight; cv.getContext("2d").drawImage(v, 0, 0);
  live = false; cancelAnimationFrame(raf); await analyseCanvas(cv).catch(e => say(e.message));
  const img = new Image(); img.src = cv.toDataURL("image/jpeg", .9); view.prepend(img); v.pause(); say("Snapshot analysed locally.");
};
$("#img").onchange = async e => {
  const f = e.target.files[0]; if (!f) return; clearMedia(); say("Loading photo…");
  const img = new Image(); img.src = URL.createObjectURL(f); await img.decode().catch(() => {});
  const k = Math.min(1, 1280 / Math.max(img.naturalWidth, img.naturalHeight)), cv = document.createElement("canvas");
  cv.width = Math.round(img.naturalWidth * k); cv.height = Math.round(img.naturalHeight * k); cv.getContext("2d").drawImage(img, 0, 0, cv.width, cv.height);
  fit(cv.width, cv.height); view.prepend(img); $("#ph").style.display = "none";
  try { await analyseCanvas(cv); say("Photo analysed locally: " + f.name); } catch (er) { say("Error: " + er.message); } e.target.value = "";
};
$("#vid").onchange = async e => {
  const f = e.target.files[0]; if (!f) return; clearMedia(); say("Loading video…");
  const v = document.createElement("video"); v.src = URL.createObjectURL(f); v.muted = true; v.playsInline = true; v.controls = true;
  await new Promise(r => v.addEventListener("loadedmetadata", r, { once: true }));
  fit(v.videoWidth, v.videoHeight); view.prepend(v); $("#ph").style.display = "none"; v.style.zIndex = 0; ov.style.zIndex = 1; ov.style.pointerEvents = "none";
  try {
    const lm = await setMode("IMAGE"), N = 12, cv = document.createElement("canvas"); cv.width = v.videoWidth; cv.height = v.videoHeight; const c2 = cv.getContext("2d");
    const acc = []; let found = 0;
    for (let i = 0; i < N; i++) {
      v.currentTime = Math.min(v.duration - .05, (i + .5) / N * v.duration); await new Promise(r => v.addEventListener("seeked", r, { once: true }));
      c2.drawImage(v, 0, 0); const L = detectImage(lm, cv); draw(L); say(`Sampling frame ${i + 1}/${N}…`);
      if (L) { inferWord(L); if (model) { found++; acc.push(model.predict(normalizeLandmarks(L)).probabilities); } }
    }
    if (!found) { say(model ? "No hand found in sampled frames." : "Model files missing; landmarks only."); $("#status").textContent = "—"; }
    else { const avg = new Float32Array(acc[0].length); acc.forEach(p => p.forEach((x, k) => avg[k] += x / acc.length)); let b = 0; avg.forEach((x, k) => { if (x > avg[b]) b = k; });
      lastPred = { index: b, label: model.classes[b], confidence: avg[b], probabilities: avg }; showPred(lastPred); say(`Video analysed locally: hand in ${found}/${N} sampled frames.`); }
  } catch (er) { say("Error: " + er.message); } e.target.value = "";
};

/* ---------- sentence, speak, copy, history ---------- */
let sent = [], hist = [];
try { hist = JSON.parse(localStorage.getItem("sa-hist") || "[]"); } catch {}
const okPred = () => lastPred && lastPred.confidence >= threshold;
function renderSent() { $("#sent").innerHTML = sent.map(l => `<span>${outputLang === "bn" ? toBn(l) : l}</span>`).join(""); }
function renderHist() { $("#hist").innerHTML = hist.slice(0, 20).map(h => `<li><b>${code(h.l)}</b><span>${(h.c * 100).toFixed(0)}% · ${new Date(h.t).toLocaleTimeString()}</span></li>`).join("") || `<li>${lang === "bn" ? "এখনো কিছু সেভ হয়নি" : "Nothing saved yet"}</li>`; }
const txt = () => sent.map(l => outputLang === "bn" ? toBn(l) : l).join(" ");
$("#add").onclick = () => { const word = lastWordPred && lastWordPred.confidence >= threshold ? (outputLang === "bn" ? lastWordPred.bn : lastWordPred.en) : okPred() ? code(lastPred.label) : null; if (!word) return say("No confident prediction to add."); sent.push(word); renderSent(); };
$("#sav").onclick = () => { if (!okPred()) return say("No confident prediction to save."); hist.unshift({ l: lastPred.label, c: lastPred.confidence, t: Date.now() }); try { localStorage.setItem("sa-hist", JSON.stringify(hist.slice(0, 50))); } catch {} renderHist(); say("Saved to history."); };
$("#hclr").onclick = () => { hist = []; try { localStorage.removeItem("sa-hist"); } catch {} renderHist(); };
const speak = s => { if (!s || !window.speechSynthesis) return say("Speech not supported here."); const u = new SpeechSynthesisUtterance(s); u.lang = "bn-BD"; speechSynthesis.cancel(); speechSynthesis.speak(u); };
$("#spk").onclick = () => speak(okPred() ? code(lastPred.label) : txt());
$("#sp2").onclick = () => speak(txt());
$("#cpy").onclick = async () => { const s = txt() || (okPred() ? code(lastPred.label) : ""); if (!s) return say("Nothing to copy."); try { await navigator.clipboard.writeText(s); say("Copied."); } catch { say("Copy blocked by the browser."); } };
$("#bk").onclick = () => { sent.pop(); renderSent(); }; $("#clr").onclick = () => { sent = []; renderSent(); };
$("#thr").oninput = e => { threshold = e.target.value / 100; $("#thrv").textContent = e.target.value; if (lastPred) showPred(lastPred); if (lastWordPred) showWord(lastWordPred); };

/* ---------- practice mode ---------- */
let target = null;
$("#pnew").onclick = () => { if (!model) return $("#pmsg").textContent = "Model files needed for practice mode."; target = model.classes[Math.floor(Math.random() * model.classes.length)]; $("#target").textContent = lang === "bn" ? toBn(target) : target; $("#pmsg").textContent = lang === "bn" ? "ক্যামেরা চালু করে ইশারা করো" : "Start the camera and sign it"; };
setInterval(() => { if (target !== null && live && okPred() && lastPred.label === target) { $("#pmsg").textContent = "✅ Match!"; target = null; } }, 400);

applyLang(); renderHist();
loadHandLandmarker().catch(() => {}); // warm up
