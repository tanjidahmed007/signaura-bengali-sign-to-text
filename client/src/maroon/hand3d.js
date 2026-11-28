const c = document.getElementById("hand"), x = c.getContext("2d"); let W, H; const dpr = Math.min(devicePixelRatio || 1, 2);
function rs() { const r = c.getBoundingClientRect(); W = r.width; H = r.height; c.width = W * dpr; c.height = H * dpr; x.setTransform(dpr, 0, 0, dpr, 0, 0); } rs(); addEventListener("resize", rs);
const P = [[0,0,0],[-.28,-.14,.05],[-.5,-.36,.08],[-.66,-.58,.1],[-.78,-.78,.1],[-.2,-.56,0],[-.22,-.88,0],[-.23,-1.1,0],[-.24,-1.28,0],[0,-.6,-.02],[.02,-.96,-.02],[.03,-1.2,-.02],[.04,-1.4,-.02],[.2,-.54,-.04],[.24,-.86,-.04],[.26,-1.06,-.04],[.28,-1.24,-.04],[.38,-.44,-.06],[.46,-.7,-.06],[.5,-.86,-.06],[.54,-1,-.06]];
const E = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
let ry = 0, ty = 0, drag = false, lx = 0, ly = 0, t = 0; const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
c.addEventListener("pointerdown", e => { drag = true; lx = e.clientX; ly = e.clientY; c.setPointerCapture(e.pointerId); });
c.addEventListener("pointermove", e => { if (drag) { ry += (e.clientX - lx) * .01; ty = Math.max(-.6, Math.min(.6, ty + (e.clientY - ly) * .008)); lx = e.clientX; ly = e.clientY; } });
c.addEventListener("pointerup", () => drag = false);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function proj(p) { const a = ry + Math.sin(t * .6) * .5, cy = Math.cos(a), sy = Math.sin(a), cx = Math.cos(ty), sx = Math.sin(ty); let X = p[0] * cy + p[2] * sy, Z = -p[0] * sy + p[2] * cy, Y = p[1] * cx - Z * sx; Z = p[1] * sx + Z * cx; const s = Math.min(W, H) * .34, f = 1.6 / (1.6 + Z * .8); return [W / 2 + X * s * f, H * .88 + (Y + .1) * s * f, Z, f]; }
(function draw() {
  if (!reduce) { t += .016; if (!drag) ry += .006; }
  x.clearRect(0, 0, W, H); const A = css("--a"), B = css("--c"), q = P.map(proj);
  const gr = x.createRadialGradient(W / 2, H * .55, 10, W / 2, H * .55, W * .5); gr.addColorStop(0, A + "30"); gr.addColorStop(1, "transparent"); x.fillStyle = gr; x.fillRect(0, 0, W, H);
  x.lineCap = "round";
  E.forEach(([a, b]) => { const p = q[a], r = q[b], g = x.createLinearGradient(p[0], p[1], r[0], r[1]); g.addColorStop(0, A); g.addColorStop(1, B); x.strokeStyle = g; x.globalAlpha = .35 + .5 * ((p[3] + r[3]) / 2 - .6); x.lineWidth = 2.2; x.shadowColor = A; x.shadowBlur = 12; x.beginPath(); x.moveTo(p[0], p[1]); x.lineTo(r[0], r[1]); x.stroke(); });
  x.globalAlpha = 1;
  q.map((p, i) => [p, i]).sort((a, b) => b[0][2] - a[0][2]).forEach(([p, i]) => { const tip = [4, 8, 12, 16, 20].includes(i); x.fillStyle = tip ? B : A; x.shadowColor = tip ? B : A; x.shadowBlur = tip ? 20 : 10; x.beginPath(); x.arc(p[0], p[1], (tip ? 5.5 : 3.6) * p[3], 0, 7); x.fill(); });
  x.shadowBlur = 0; requestAnimationFrame(draw);
})();
