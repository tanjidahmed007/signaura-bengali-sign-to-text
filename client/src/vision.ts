import { FilesetResolver, HandLandmarker, type NormalizedLandmark } from '@mediapipe/tasks-vision'

const WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm'
const HAND_MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'

let handLandmarkerPromise: Promise<HandLandmarker> | undefined

export function loadHandLandmarker() {
  if (!handLandmarkerPromise) {
    handLandmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(WASM_URL)
      return HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HAND_MODEL_URL },
        runningMode: 'VIDEO',
        numHands: 1,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.55,
      })
    })().catch((error) => {
      handLandmarkerPromise = undefined
      throw error
    })
  }
  return handLandmarkerPromise
}

function asFinite(value: number | undefined) {
  return typeof value === 'number' && Number.isFinite(value) ? value : 0
}

/** Convert MediaPipe's 21 landmarks into the model's wrist-relative, scale-normalized 63 values. */
export function normalizeLandmarks(landmarks: NormalizedLandmark[]) {
  if (landmarks.length < 21) throw new Error('A complete 21-point hand landmark set is required.')
  const wrist = landmarks[0]
  if (!wrist) throw new Error('The wrist landmark is missing.')
  const wristX = asFinite(wrist.x)
  const wristY = asFinite(wrist.y)
  const wristZ = asFinite(wrist.z)
  const relative = landmarks.slice(0, 21).map((landmark) => ({
    x: asFinite(landmark.x) - wristX,
    y: asFinite(landmark.y) - wristY,
    z: asFinite(landmark.z) - wristZ,
  }))
  const scale = Math.max(...relative.map((point) => Math.hypot(point.x, point.y, point.z)), 1e-6)
  const features = new Float32Array(63)
  relative.forEach((point, index) => {
    features[index * 3] = point.x / scale
    features[index * 3 + 1] = point.y / scale
    features[index * 3 + 2] = point.z / scale
  })
  return features
}

export function firstHand(result: { landmarks: NormalizedLandmark[][] }) {
  return result.landmarks[0] ?? null
}
