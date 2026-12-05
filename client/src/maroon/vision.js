const VER = "0.10.35";
const BUNDLE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VER}/vision_bundle.mjs`;
const WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VER}/wasm`;
const TASK = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
export const CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
let lm = null, mode = "VIDEO", loading = null;
export function loadHandLandmarker() {
  if (!loading) loading = (async () => {
    try {
      const { FilesetResolver, HandLandmarker } = await import(BUNDLE);
      const fs = await FilesetResolver.forVisionTasks(WASM);
      lm = await HandLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: TASK }, runningMode: "VIDEO", numHands: 2, minHandDetectionConfidence: .35, minHandPresenceConfidence: .35, minTrackingConfidence: .35 });
      return lm;
    } catch (e) {
      throw new Error(`MediaPipe hand model load failed: ${e?.message || e}`);
    }
  })().catch(e => { loading = null; throw e; });
  return loading;
}
export async function setMode(m) { const h = await loadHandLandmarker(); if (mode !== m) { await h.setOptions({ runningMode: m }); mode = m; } return h; }
function largestHand(hands) {
  return hands.reduce((best, hand) => {
    if (!best) return hand;
    const xs = hand.map(p => p.x), ys = hand.map(p => p.y);
    const area = (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
    const bx = best.map(p => p.x), by = best.map(p => p.y);
    const bestArea = (Math.max(...bx) - Math.min(...bx)) * (Math.max(...by) - Math.min(...by));
    return area > bestArea ? hand : best;
  }, null);
}
export const detectVideo = (h, v, t) => largestHand(h.detectForVideo(v, t).landmarks || []);
export const detectImage = (h, src) => largestHand(h.detect(src).landmarks || []);
// wrist-relative, scale-normalised 63 values (identical to the trained pipeline)
export function normalizeLandmarks(L) {
  const w = L[0], rel = L.slice(0, 21).map(p => ({ x: p.x - w.x, y: p.y - w.y, z: p.z - w.z }));
  const s = Math.max(...rel.map(p => Math.hypot(p.x, p.y, p.z)), 1e-6), f = new Float32Array(63);
  rel.forEach((p, i) => { f[i * 3] = p.x / s; f[i * 3 + 1] = p.y / s; f[i * 3 + 2] = p.z / s; });
  return f;
}
