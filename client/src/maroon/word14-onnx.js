import * as ort from "onnxruntime-web";

const BASE = (import.meta.env.BASE_URL || "/").replace(/\/$/, "");

export class BanglaWord14Model {
  static async load() {
    ort.env.wasm.wasmPaths = `${BASE}/ort/`;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    const labels = await fetch(`${BASE}/models/signaura-bangla-word14-labels.json`).then(r => {
      if (!r.ok) throw new Error(`word labels HTTP ${r.status}`);
      return r.json();
    });
    const session = await ort.InferenceSession.create(`${BASE}/models/signaura-bangla-word14-mobilenetv3.onnx`, {
      executionProviders: ["wasm"], graphOptimizationLevel: "all",
    });
    return new BanglaWord14Model(session, labels);
  }

  constructor(session, labels) {
    this.session = session;
    this.labels = labels.classes;
    this.confThreshold = labels.threshold.confidence;
    this.marginThreshold = labels.threshold.margin;
    this.mean = labels.input.mean;
    this.std = labels.input.std;
  }

  async predictView(source, view) {
    const canvas = document.createElement("canvas");
    const size = 224;
    canvas.width = size; canvas.height = size;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const w = source.width || source.videoWidth || size, h = source.height || source.videoHeight || size;
    const side = Math.min(w, h) * view.scale;
    const sx = view.kind === "full" ? 0 : (w - side) / 2, sy = view.kind === "full" ? 0 : (h - side) / 2;
    const sw = view.kind === "full" ? w : side, sh = view.kind === "full" ? h : side;
    ctx.drawImage(source, sx, sy, sw, sh, 0, 0, size, size);
    const pixels = ctx.getImageData(0, 0, size, size).data;
    const data = new Float32Array(3 * size * size);
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const p = (y * size + x) * 4, q = y * size + x;
      data[q] = (pixels[p] / 255 - this.mean[0]) / this.std[0];
      data[size * size + q] = (pixels[p + 1] / 255 - this.mean[1]) / this.std[1];
      data[2 * size * size + q] = (pixels[p + 2] / 255 - this.mean[2]) / this.std[2];
    }
    const result = await this.session.run({ images: new ort.Tensor("float32", data, [1, 3, size, size]) });
    const logits = result.logits.data;
    const max = Math.max(...logits);
    const exps = Array.from(logits, v => Math.exp(v - max));
    const total = exps.reduce((a, v) => a + v, 0);
    const probabilities = exps.map(v => v / total);
    const order = probabilities.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
    const confidence = order[0][0], margin = order[0][0] - order[1][0], index = order[0][1];
    const label = this.labels[index];
    return { index, classNo: label.class, bn: label.bn, en: label.en, confidence, margin, probabilities, view: view.kind };
  }

  async predictCanvas(source) {
    const views = [
      { kind: "full", scale: 1 },
      { kind: "center-crop", scale: 0.72 },
      { kind: "center-crop-wide", scale: 0.84 },
    ];
    const candidates = [];
    for (const view of views) candidates.push(await this.predictView(source, view));
    const best = candidates.sort((a, b) => b.confidence - a.confidence)[0];
    return {
      ...best,
      accepted: best.confidence >= this.confThreshold && best.margin >= this.marginThreshold,
      imageCandidate: true,
      modelName: "14-class Bangla-English word CNN",
      viewsTested: candidates.length,
    };
  }
}
