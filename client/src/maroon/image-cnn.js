import * as tf from "@tensorflow/tfjs";
import * as tflite from "@tensorflow/tfjs-tflite";

const BASE = (import.meta.env.BASE_URL || "/").replace(/\/$/, "");

export class BanglaImageCNN {
  static async load() {
    tflite.setWasmPath(`${BASE}/tflite/`);
    await tf.ready();
    const [model, labelRes] = await Promise.all([
      tflite.loadTFLiteModel(`${BASE}/models/signaura-rsbdsl38-fp32.tflite`),
      fetch(`${BASE}/models/signaura-rsbdsl38-labels-v1.json`).then(r => {
        if (!r.ok) throw new Error(`image labels HTTP ${r.status}`);
        return r.json();
      }),
    ]);
    if (!model.inputs?.[0] || model.inputs[0].shape.join(",") !== "1,224,224,3") {
      throw new Error("unsupported RSBdSL38 image model input");
    }
    return new BanglaImageCNN(model, labelRes);
  }

  constructor(model, labels) {
    this.model = model;
    this.labelsBn = labels.labels_bn;
    this.labelsEn = labels.labels_en;
    this.classes = labels.class_order.map(String);
  }

  async predictCanvas(source) {
    const output = tf.tidy(() => {
      let input = tf.browser.fromPixels(source).toFloat();
      input = tf.image.resizeBilinear(input, [224, 224]);
      input = input.div(255).expandDims(0);
      return this.model.predict(input);
    });
    const probabilities = Array.from(await output.data());
    output.dispose();
    const order = probabilities.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
    const confidence = order[0][0], margin = order[0][0] - order[1][0], index = order[0][1];
    return {
      index,
      classNo: this.classes[index],
      bn: this.labelsBn[index],
      en: this.labelsEn[index],
      confidence,
      margin,
      accepted: confidence >= .80 && margin >= .18,
      imageCandidate: true,
      probabilities,
      modelName: "RSBdSL38 38-class image CNN",
    };
  }
}
