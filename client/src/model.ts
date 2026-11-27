export type ModelPrediction = {
  index: number
  label: string
  confidence: number
  probabilities: Float32Array
}

type ModelMetadata = {
  format: string
  classes: string[]
  landmarks_per_frame: number
  weight_shapes: number[][]
  weight_order: string[]
}

type GruWeights = {
  kernel: Float32Array
  recurrentKernel: Float32Array
  bias: Float32Array
  inputSize: number
  units: number
}

const MODEL_BASE = `${import.meta.env.BASE_URL}models/`
const MODEL_META_URL = `${MODEL_BASE}signaura-bengali-gru-v1.json`
const MODEL_BINARY_URL = `${MODEL_BASE}signaura-bengali-gru-v1.bin`

function sigmoid(value: number) {
  return 1 / (1 + Math.exp(-value))
}

function readGruWeights(weights: Float32Array[], inputSize: number, units: number): GruWeights {
  return { kernel: weights[0], recurrentKernel: weights[1], bias: weights[2], inputSize, units }
}

function gruStep(input: Float32Array, weights: GruWeights) {
  const { kernel, recurrentKernel, bias, inputSize, units } = weights
  const previous = new Float32Array(units)
  const inputGates = new Float32Array(units * 3)
  const recurrentGates = new Float32Array(units * 3)

  for (let row = 0; row < inputSize; row += 1) {
    const value = input[row]
    const rowOffset = row * units * 3
    for (let gate = 0; gate < units * 3; gate += 1) {
      inputGates[gate] += value * kernel[rowOffset + gate]
    }
  }

  // Keras GRU(reset_after=true) stores [input_bias, recurrent_bias].
  for (let row = 0; row < units; row += 1) {
    const rowOffset = row * units * 3
    const value = previous[row]
    for (let gate = 0; gate < units * 3; gate += 1) {
      recurrentGates[gate] += value * recurrentKernel[rowOffset + gate]
    }
  }

  const output = new Float32Array(units)
  const recurrentBiasOffset = units * 3
  for (let unit = 0; unit < units; unit += 1) {
    const zBias = bias[unit] + bias[recurrentBiasOffset + unit]
    const rBias = bias[units + unit] + bias[recurrentBiasOffset + units + unit]
    const hBias = bias[units * 2 + unit]
    const recurrentHBias = bias[recurrentBiasOffset + units * 2 + unit]
    const z = sigmoid(inputGates[unit] + recurrentGates[unit] + zBias)
    const r = sigmoid(inputGates[units + unit] + recurrentGates[units + unit] + rBias)
    const candidate = Math.tanh(inputGates[units * 2 + unit] + hBias + r * (recurrentGates[units * 2 + unit] + recurrentHBias))
    output[unit] = z * previous[unit] + (1 - z) * candidate
  }
  return output
}

function denseSoftmax(input: Float32Array, kernel: Float32Array, bias: Float32Array) {
  const logits = new Float32Array(bias)
  const classes = bias.length
  for (let row = 0; row < input.length; row += 1) {
    const value = input[row]
    for (let column = 0; column < classes; column += 1) {
      logits[column] += value * kernel[row * classes + column]
    }
  }
  let max = -Infinity
  for (const value of logits) max = Math.max(max, value)
  let sum = 0
  for (let index = 0; index < classes; index += 1) {
    logits[index] = Math.exp(logits[index] - max)
    sum += logits[index]
  }
  for (let index = 0; index < classes; index += 1) logits[index] /= sum
  return logits
}

export class SignAuraModel {
  private constructor(private readonly metadata: ModelMetadata, private readonly weights: Float32Array[]) {}

  static async load() {
    const [metadataResponse, binaryResponse] = await Promise.all([fetch(MODEL_META_URL), fetch(MODEL_BINARY_URL)])
    if (!metadataResponse.ok || !binaryResponse.ok) throw new Error('The browser model files could not be loaded.')
    const metadata = (await metadataResponse.json()) as ModelMetadata
    if (metadata.format !== 'signaura-gru-f32-v1') throw new Error('Unsupported SignAura browser model format.')
    const buffer = await binaryResponse.arrayBuffer()
    const allWeights = new Float32Array(buffer)
    const weights: Float32Array[] = []
    let offset = 0
    for (const shape of metadata.weight_shapes) {
      const length = shape.reduce((product, dimension) => product * dimension, 1)
      weights.push(allWeights.subarray(offset, offset + length))
      offset += length
    }
    if (offset !== allWeights.length || weights.length !== 8) throw new Error('The SignAura browser model is incomplete.')
    return new SignAuraModel(metadata, weights)
  }

  predict(features: Float32Array): ModelPrediction {
    if (features.length !== this.metadata.landmarks_per_frame) throw new Error('Expected 63 normalized hand landmark values.')
    const first = gruStep(features, readGruWeights(this.weights.slice(0, 3), 63, 128))
    const second = gruStep(first, readGruWeights(this.weights.slice(3, 6), 128, 64))
    const probabilities = denseSoftmax(second, this.weights[6], this.weights[7])
    let index = 0
    for (let candidate = 1; candidate < probabilities.length; candidate += 1) {
      if (probabilities[candidate] > probabilities[index]) index = candidate
    }
    return { index, label: this.metadata.classes[index] ?? String(index), confidence: probabilities[index], probabilities }
  }

  get classes() {
    return this.metadata.classes
  }
}
