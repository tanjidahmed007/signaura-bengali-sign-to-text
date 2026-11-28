const BASE = (import.meta.env.BASE_URL || "/").replace(/\/$/, "");

function softmax(scores) {
  const max = Math.max(...scores);
  const exps = scores.map(v => Math.exp(Math.max(-60, v - max)));
  const total = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map(v => v / total);
}

export class BanglaWordModel {
  static async load() {
    const res = await fetch(`${BASE}/models/signaura-bangla-words-v1.json`);
    if (!res.ok) throw new Error(`word model HTTP ${res.status}`);
    return new BanglaWordModel(await res.json());
  }

  constructor(meta) {
    this.meta = meta;
    this.classes = meta.classes;
    this.labelsBn = meta.labels_bn;
    this.labelsEn = meta.labels_en;
    this.mean = Float32Array.from(meta.scaler_mean);
    this.scale = Float32Array.from(meta.scaler_scale);
    this.weights = meta.weights.map(row => Float32Array.from(row));
    this.bias = Float32Array.from(meta.bias);
  }

  predict(features) {
    const scores = this.weights.map((row, i) => {
      let value = this.bias[i] || 0;
      for (let j = 0; j < row.length; j++) value += row[j] * ((features[j] - this.mean[j]) / (this.scale[j] || 1));
      return value;
    });
    const probabilities = softmax(scores);
    let index = 0;
    probabilities.forEach((v, i) => { if (v > probabilities[index]) index = i; });
    return { index, classNo: this.classes[index], bn: this.labelsBn[index], en: this.labelsEn[index], confidence: probabilities[index], probabilities };
  }

  fromProbabilities(probabilities) {
    let index = 0;
    probabilities.forEach((v, i) => { if (v > probabilities[index]) index = i; });
    return { index, classNo: this.classes[index], bn: this.labelsBn[index], en: this.labelsEn[index], confidence: probabilities[index], probabilities };
  }
}
