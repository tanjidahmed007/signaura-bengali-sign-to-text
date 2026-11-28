// Browser port of the trained SignAura GRU (Keras GRU reset_after=true) + softmax.
const sig = v => 1 / (1 + Math.exp(-v));
function gruStep(x, w, inSize, units) {
  const [kernel, rec, bias] = w, U3 = units * 3, g = new Float32Array(U3), out = new Float32Array(units);
  for (let r = 0; r < inSize; r++) { const v = x[r], o = r * U3; for (let k = 0; k < U3; k++) g[k] += v * kernel[o + k]; }
  const rb = U3; // recurrent bias offset; previous state is zero (sequence_length = 1)
  for (let u = 0; u < units; u++) {
    const z = sig(g[u] + bias[u] + bias[rb + u]);
    const r = sig(g[units + u] + bias[units + u] + bias[rb + units + u]);
    const c = Math.tanh(g[2 * units + u] + bias[2 * units + u] + r * bias[rb + 2 * units + u]);
    out[u] = (1 - z) * c; // z * previous(=0) vanishes
  }
  return out;
}
function dense(x, k, b) {
  const n = b.length, l = new Float32Array(b);
  for (let r = 0; r < x.length; r++) for (let c = 0; c < n; c++) l[c] += x[r] * k[r * n + c];
  let m = -Infinity; for (const v of l) m = Math.max(m, v);
  let s = 0; for (let i = 0; i < n; i++) { l[i] = Math.exp(l[i] - m); s += l[i]; }
  for (let i = 0; i < n; i++) l[i] /= s;
  return l;
}
export class SignAuraModel {
  constructor(meta, w) { this.meta = meta; this.w = w; this.classes = meta.classes; }
  static async load(base = "models/") {
    const [mr, br] = await Promise.all([fetch(base + "signaura-bengali-gru-v1.json"), fetch(base + "signaura-bengali-gru-v1.bin")]);
    if (!mr.ok || !br.ok) throw new Error("model files not found in /models");
    const meta = await mr.json();
    if (meta.format !== "signaura-gru-f32-v1") throw new Error("unsupported model format");
    const all = new Float32Array(await br.arrayBuffer()); let off = 0;
    const w = meta.weight_shapes.map(s => { const n = s.reduce((a, b) => a * b, 1); const a = all.subarray(off, off + n); off += n; return a; });
    if (w.length !== 8 || off !== all.length) throw new Error("model file is incomplete");
    return new SignAuraModel(meta, w);
  }
  predict(f) {
    const a = gruStep(f, this.w.slice(0, 3), 63, 128), b = gruStep(a, this.w.slice(3, 6), 128, 64);
    const p = dense(b, this.w[6], this.w[7]); let i = 0;
    for (let k = 1; k < p.length; k++) if (p[k] > p[i]) i = k;
    return { index: i, label: this.classes[i] ?? String(i), confidence: p[i], probabilities: p };
  }
}
