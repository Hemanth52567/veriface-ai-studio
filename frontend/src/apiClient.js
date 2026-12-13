import {
  analyzeBatchInBrowser,
  analyzeFrameInBrowser,
  getBrowserModelStatus,
  warmupBrowserModels,
} from './localForensics';

export const IS_LOCAL =
  typeof window !== 'undefined' &&
  ['127.0.0.1', 'localhost'].includes(window.location.hostname);

let _warmupStarted = false;

export async function fetchHealth() {
  if (IS_LOCAL) {
    const resp = await fetch('/api/health', { signal: AbortSignal.timeout(2500) });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return await resp.json();
  }

  if (!_warmupStarted) {
    _warmupStarted = true;
    warmupBrowserModels();
  }
  const st = getBrowserModelStatus();

  if (st.landmarkerReady && st.ortReady) {
    return {
      status: 'ok',
      mode: 'browser-ai',
      trained_weights: true,
      ai_model: 'Deep-Fake-Detector-v2 (ViT-Base INT8 · In-Browser WASM)',
      face_mesh_ready: true,
      channels: ['spatial-vit', 'hemodynamics-pos', 'ocular-iou', 'fusion'],
    };
  }

  if (st.landmarkerReady) {
    return {
      status: 'ok',
      mode: 'browser-ai',
      trained_weights: false,
      ai_model: st.error || 'Loading ViT-Base INT8 ONNX model…',
      face_mesh_ready: true,
      channels: ['mediapipe-tracking', 'hemodynamics-pos', 'ocular-iou'],
    };
  }

  return {
    status: st.error ? 'offline' : 'waking',
    mode: 'browser-ai',
    trained_weights: false,
    error: st.error || undefined,
    engine: 'Loading MediaPipe FaceLandmarker + ViT ONNX in browser…',
  };
}

export async function analyzeFrame(payload) {
  if (IS_LOCAL) {
    const resp = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(12000),
    });
    if (!resp.ok) throw new Error(`API returned ${resp.status}`);
    return await resp.json();
  }
  return await analyzeFrameInBrowser(payload);
}

export async function analyzeBatch(payload) {
  if (IS_LOCAL) {
    const resp = await fetch('/api/analyze/batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(30000),
    });
    if (!resp.ok) throw new Error(`Batch API returned ${resp.status}`);
    return await resp.json();
  }
  return await analyzeBatchInBrowser(payload);
}
