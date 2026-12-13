import {
  analyzeBatchInBrowser,
  analyzeFrameInBrowser,
  areBrowserModelsReady,
  warmupBrowserModels,
} from './localForensics';

export const IS_LOCAL =
  typeof window !== 'undefined' &&
  ['127.0.0.1', 'localhost'].includes(window.location.hostname);

export async function fetchHealth() {
  if (IS_LOCAL) {
    const resp = await fetch('/api/health', { signal: AbortSignal.timeout(2500) });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return await resp.json();
  }

  if (!areBrowserModelsReady()) {
    warmupBrowserModels().catch(() => {});
    return {
      status: 'waking',
      mode: 'browser-ai',
      trained_weights: true,
      engine: 'Loading MediaPipe FaceLandmarker + ViT ONNX in browser…',
    };
  }

  return {
    status: 'ok',
    mode: 'browser-ai',
    trained_weights: true,
    ai_model: 'Deep-Fake-Detector-v2 (ViT-Base INT8 · In-Browser WASM)',
    face_mesh_ready: true,
    channels: ['spatial-vit', 'hemodynamics-pos', 'ocular-iou', 'fusion'],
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
