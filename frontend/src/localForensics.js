// Full client-side VeriFace AI engine for standalone GitHub Pages:
// MediaPipe FaceLandmarker (478 landmarks) + ViT ONNX Deepfake Classifier + POS rPPG + Ocular IoU + Two-Pass Fusion

import { FilesetResolver, FaceLandmarker } from '@mediapipe/tasks-vision';
import * as ort from 'onnxruntime-web/wasm';

const BASE = import.meta.env.BASE_URL || '/';

let _landmarkerPromise = null;
let _ortPromise = null;
let _landmarkerReady = false;
let _ortReady = false;
let _lastError = null;

export function getBrowserModelStatus() {
  return {
    landmarkerReady: _landmarkerReady,
    ortReady: _ortReady,
    ready: _landmarkerReady && _ortReady,
    error: _lastError,
  };
}

export async function warmupBrowserModels() {
  try {
    await getLandmarker();
    _landmarkerReady = true;
  } catch (err) {
    _lastError = `MediaPipe: ${err.message || err}`;
  }
  try {
    await getOrtSession();
    _ortReady = true;
  } catch (err) {
    _lastError = `ViT ONNX: ${err.message || err}`;
  }
}

async function getLandmarker() {
  if (!_landmarkerPromise) {
    _landmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(`${BASE}wasm/mediapipe`);
      const lm = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: `${BASE}models/face_landmarker.task`,
        },
        runningMode: 'IMAGE',
        numFaces: 1,
        minFaceDetectionConfidence: 0.45,
        minFacePresenceConfidence: 0.45,
      });
      _landmarkerReady = true;
      return lm;
    })().catch((err) => {
      _landmarkerPromise = null;
      throw err;
    });
  }
  return _landmarkerPromise;
}

async function getOrtSession() {
  if (!_ortPromise) {
    _ortPromise = (async () => {
      ort.env.wasm.wasmPaths = {
        wasm: `${BASE}wasm/ort/ort-wasm-simd-threaded.wasm`,
        mjs: `${BASE}wasm/ort/ort-wasm-simd-threaded.mjs`,
      };
      ort.env.wasm.numThreads = 1;
      const sess = await ort.InferenceSession.create(`${BASE}models/deepfake_vit_int8.onnx`, {
        executionProviders: ['wasm'],
      });
      _ortReady = true;
      return sess;
    })().catch((err) => {
      _ortPromise = null;
      throw err;
    });
  }
  return _ortPromise;
}

function decodeImageToCanvas(jpegB64) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const w = Math.min(480, img.width || 480);
      const h = Math.max(1, Math.round((w * (img.height || 360)) / (img.width || 480)));
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(img, 0, 0, w, h);
      resolve({ canvas: c, ctx, w, h, data: ctx.getImageData(0, 0, w, h).data });
    };
    img.onerror = () => reject(new Error('Invalid JPEG frame'));
    img.src = jpegB64.startsWith('data:') ? jpegB64 : `data:image/jpeg;base64,${jpegB64}`;
  });
}

function clampBox(x1, y1, x2, y2) {
  const cx1 = Math.max(0, Math.min(0.98, x1));
  const cy1 = Math.max(0, Math.min(0.98, y1));
  const cx2 = Math.max(cx1 + 0.02, Math.min(1.0, x2));
  const cy2 = Math.max(cy1 + 0.02, Math.min(1.0, y2));
  return [
    Number(cx1.toFixed(4)),
    Number(cy1.toFixed(4)),
    Number((cx2 - cx1).toFixed(4)),
    Number((cy2 - cy1).toFixed(4)),
  ];
}

function extractRois(landmarks) {
  let fx1 = 1;
  let fy1 = 1;
  let fx2 = 0;
  let fy2 = 0;
  for (const lm of landmarks) {
    if (lm.x < fx1) fx1 = lm.x;
    if (lm.y < fy1) fy1 = lm.y;
    if (lm.x > fx2) fx2 = lm.x;
    if (lm.y > fy2) fy2 = lm.y;
  }
  const fh = Math.max(fy2 - fy1, 0.05);
  return {
    face_bbox: clampBox(fx1, fy1, fx2, fy2),
    forehead: clampBox(
      landmarks[109].x,
      Math.max(fy1, landmarks[10].y + 0.01 * fh),
      landmarks[338].x,
      landmarks[151].y + 0.04 * fh
    ),
    left_cheek: clampBox(landmarks[116].x, landmarks[118].y, landmarks[101].x, landmarks[205].y),
    right_cheek: clampBox(landmarks[330].x, landmarks[347].y, landmarks[345].x, landmarks[425].y),
  };
}

function eyeHighlightPatch(gray, w, h, cx, cy, radius) {
  const r = Math.max(8, Math.min(18, radius));
  if (cx < r || cy < r || cx + r >= w || cy + r >= h) return { pts: null, offset: null };

  const vals = [];
  let peak = 0;
  for (let y = cy - r; y < cy + r; y++) {
    for (let x = cx - r; x < cx + r; x++) {
      const v = gray[y * w + x];
      vals.push(v);
      if (v > peak) peak = v;
    }
  }
  const sorted = [...vals].sort((a, b) => a - b);
  const med = sorted[Math.floor(sorted.length / 2)];
  if (peak - med < 20) return { pts: null, offset: null };

  const thresh = Math.max(med + 15, Math.ceil(0.82 * peak));
  const pts = [];
  let sumX = 0;
  let sumY = 0;
  const patchW = r * 2;
  for (let py = 0; py < patchW; py++) {
    for (let px = 0; px < patchW; px++) {
      if (vals[py * patchW + px] >= thresh) {
        pts.push([px, py]);
        sumX += px;
        sumY += py;
      }
    }
  }
  if (pts.length < 2 || pts.length > 0.3 * vals.length) return { pts: null, offset: null };
  return {
    pts,
    offset: [sumX / pts.length - r, sumY / pts.length - r],
    patchW,
  };
}

function analyzeOcularClient(gray, w, h, landmarks, irisHistory) {
  const lLm = landmarks[468];
  const rLm = landmarks[473];
  const lRad = landmarks.length >= 478 ? Math.max(8, Math.round(Math.abs(landmarks[469].x - landmarks[471].x) * w * 0.7)) : 8;
  const rRad = landmarks.length >= 478 ? Math.max(8, Math.round(Math.abs(landmarks[474].x - landmarks[476].x) * w * 0.7)) : 8;
  const radius = Math.max(lRad, rRad);

  const lx = Math.round(lLm.x * w);
  const ly = Math.round(lLm.y * h);
  const rx = Math.round(rLm.x * w);
  const ry = Math.round(rLm.y * h);

  const a = eyeHighlightPatch(gray, w, h, lx, ly, radius);
  const b = eyeHighlightPatch(gray, w, h, rx, ry, radius);

  let eyeIou = null;
  let divergenceDeg = null;

  if (a.pts && b.pts) {
    const aMeanX = a.pts.reduce((s, p) => s + p[0], 0) / a.pts.length;
    const aMeanY = a.pts.reduce((s, p) => s + p[1], 0) / a.pts.length;
    const bMirrored = b.pts.map(([x, y]) => [b.patchW - 1 - x, y]);
    const bMeanX = bMirrored.reduce((s, p) => s + p[0], 0) / bMirrored.length;
    const bMeanY = bMirrored.reduce((s, p) => s + p[1], 0) / bMirrored.length;
    const shiftX = Math.floor(aMeanX - bMeanX + 0.5);
    const shiftY = Math.floor(aMeanY - bMeanY + 0.5);

    const setA = new Set(a.pts.map(([x, y]) => `${x},${y}`));
    const setB = new Set(bMirrored.map(([x, y]) => `${x + shiftX},${y + shiftY}`));
    let inter = 0;
    for (const k of setA) if (setB.has(k)) inter += 1;
    const union = setA.size + setB.size - inter;
    if (union > 0) eyeIou = Number((inter / union).toFixed(3));

    const [v1x, v1y] = a.offset;
    const [v2x, v2y] = b.offset;
    const n1 = Math.hypot(v1x, v1y);
    const n2 = Math.hypot(v2x, v2y);
    if (n1 >= 0.35 && n2 >= 0.35) {
      const cosA = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (n1 * n2)));
      divergenceDeg = Number(((Math.acos(cosA) * 180) / Math.PI).toFixed(1));
    } else {
      divergenceDeg = 0;
    }
  }

  const lEyeW = Math.max(1e-4, Math.abs(landmarks[133].x - landmarks[33].x));
  const rEyeW = Math.max(1e-4, Math.abs(landmarks[263].x - landmarks[362].x));
  const currentIris = [
    Number(((lLm.x - landmarks[33].x) / lEyeW).toFixed(4)),
    Number(((rLm.x - landmarks[362].x) / rEyeW).toFixed(4)),
  ];

  let gazeJitter = null;
  if (irisHistory && irisHistory.length >= 5) {
    const hist = [...irisHistory, currentIris];
    const diffs = [];
    for (let i = 1; i < hist.length; i++) {
      diffs.push((hist[i][0] - hist[i][1]) - (hist[i - 1][0] - hist[i - 1][1]));
    }
    const m = diffs.reduce((s, v) => s + v, 0) / diffs.length;
    const variance = diffs.reduce((s, v) => s + (v - m) ** 2, 0) / diffs.length;
    gazeJitter = Number((Math.sqrt(variance) * 100).toFixed(3));
  }

  const ear = (p1, p2, p3, p4, p5, p6) => {
    const v1 = Math.hypot(landmarks[p2].x - landmarks[p6].x, landmarks[p2].y - landmarks[p6].y);
    const v2 = Math.hypot(landmarks[p3].x - landmarks[p5].x, landmarks[p3].y - landmarks[p5].y);
    const horiz = Math.max(1e-4, Math.hypot(landmarks[p1].x - landmarks[p4].x, landmarks[p1].y - landmarks[p4].y));
    return (v1 + v2) / (2 * horiz);
  };
  const earAvg = Number((0.5 * (ear(33, 160, 158, 133, 153, 144) + ear(362, 385, 387, 263, 373, 380))).toFixed(3));
  const spanX = Math.max(1e-4, landmarks[454].x - landmarks[234].x);
  const headYaw = Number((((landmarks[1].x - landmarks[234].x) / spanX) - 0.5).toFixed(3));

  let ocularAuth = null;
  if (eyeIou != null && divergenceDeg != null) {
    const divScore = Math.max(0, 1 - Math.max(0, divergenceDeg - 10) / 35);
    const iouScore = Math.min(1, eyeIou / 0.65);
    const jitterPen = gazeJitter != null && gazeJitter > 1.8 ? Math.min(0.35, (gazeJitter - 1.8) * 0.12) : 0;
    ocularAuth = Number(Math.max(0, Math.min(1, 0.55 * divScore + 0.45 * iouScore - jitterPen)).toFixed(3));
  }

  return {
    eye_iou: eyeIou,
    divergence_deg: divergenceDeg,
    gaze_jitter: gazeJitter,
    ocular_authenticity: ocularAuth,
    ear: earAvg,
    head_yaw: headYaw,
    current_iris: currentIris,
    overlays: {
      left_iris: [Number(lLm.x.toFixed(4)), Number(lLm.y.toFixed(4))],
      right_iris: [Number(rLm.x.toFixed(4)), Number(rLm.y.toFixed(4))],
      left_highlight_offset: a.offset ? [Number((a.offset[0] / w).toFixed(4)), Number((a.offset[1] / h).toFixed(4))] : null,
      right_highlight_offset: b.offset ? [Number((b.offset[0] / w).toFixed(4)), Number((b.offset[1] / h).toFixed(4))] : null,
    },
  };
}

async function runVitOnFaceCrop(canvas, w, h, faceBbox) {
  const session = await getOrtSession();
  const t0 = performance.now();
  const [bx, by, bw, bh] = faceBbox;
  const x1 = bx * w;
  const y1 = by * h;
  const pw = bw * w;
  const ph = bh * h;
  const mx = 0.18 * pw;
  const my = 0.18 * ph;
  const cx1 = Math.max(0, Math.floor(x1 - mx));
  const cy1 = Math.max(0, Math.floor(y1 - my));
  const cx2 = Math.min(w, Math.ceil(x1 + pw + mx));
  const cy2 = Math.min(h, Math.ceil(y1 + ph + my));

  const cropCanvas = document.createElement('canvas');
  cropCanvas.width = 224;
  cropCanvas.height = 224;
  const cctx = cropCanvas.getContext('2d', { willReadFrequently: true });
  cctx.drawImage(canvas, cx1, cy1, Math.max(1, cx2 - cx1), Math.max(1, cy2 - cy1), 0, 0, 224, 224);
  const cropData = cctx.getImageData(0, 0, 224, 224).data;

  const floatData = new Float32Array(3 * 224 * 224);
  const plane = 224 * 224;
  for (let i = 0; i < plane; i++) {
    floatData[i] = cropData[i * 4] / 127.5 - 1.0;
    floatData[plane + i] = cropData[i * 4 + 1] / 127.5 - 1.0;
    floatData[2 * plane + i] = cropData[i * 4 + 2] / 127.5 - 1.0;
  }

  const tensor = new ort.Tensor('float32', floatData, [1, 3, 224, 224]);
  const out = await session.run({ [session.inputNames[0]]: tensor });
  const logits = out[session.outputNames[0]].data;
  const maxL = Math.max(logits[0], logits[1]);
  const e0 = Math.exp(logits[0] - maxL);
  const e1 = Math.exp(logits[1] - maxL);
  const realProb = e0 / (e0 + e1);
  const fakeProb = e1 / (e0 + e1);

  return {
    real_prob: Number(realProb.toFixed(4)),
    fake_prob: Number(fakeProb.toFixed(4)),
    ai_inference_ms: Number((performance.now() - t0).toFixed(1)),
  };
}

function posProjection(rgb, fs) {
  const n = rgb.length;
  const winLen = Math.max(10, Math.round(1.6 * fs));
  if (n <= winLen) {
    const mean = [0, 0, 0];
    for (const p of rgb) {
      mean[0] += p[0]; mean[1] += p[1]; mean[2] += p[2];
    }
    mean[0] /= n; mean[1] /= n; mean[2] /= n;
    const s1 = [];
    const s2 = [];
    for (const p of rgb) {
      const r = p[0] / (mean[0] + 1e-6);
      const g = p[1] / (mean[1] + 1e-6);
      const b = p[2] / (mean[2] + 1e-6);
      s1.push(g - b);
      s2.push(g + b - 2 * r);
    }
    const std = (arr) => {
      const m = arr.reduce((a, v) => a + v, 0) / arr.length;
      return Math.sqrt(arr.reduce((a, v) => a + (v - m) ** 2, 0) / arr.length);
    };
    const alpha = std(s1) / (std(s2) + 1e-6);
    return s1.map((v, i) => v + alpha * s2[i]);
  }
  const pulse = new Array(n).fill(0);
  for (let start = 0; start <= n - winLen; start++) {
    const seg = rgb.slice(start, start + winLen);
    const mean = [0, 0, 0];
    for (const p of seg) {
      mean[0] += p[0]; mean[1] += p[1]; mean[2] += p[2];
    }
    mean[0] /= winLen; mean[1] /= winLen; mean[2] /= winLen;
    const s1 = [];
    const s2 = [];
    for (const p of seg) {
      const r = p[0] / (mean[0] + 1e-6);
      const g = p[1] / (mean[1] + 1e-6);
      const b = p[2] / (mean[2] + 1e-6);
      s1.push(g - b);
      s2.push(g + b - 2 * r);
    }
    const m1 = s1.reduce((a, v) => a + v, 0) / winLen;
    const m2 = s2.reduce((a, v) => a + v, 0) / winLen;
    const std1 = Math.sqrt(s1.reduce((a, v) => a + (v - m1) ** 2, 0) / winLen);
    const std2 = Math.sqrt(s2.reduce((a, v) => a + (v - m2) ** 2, 0) / winLen);
    const alpha = std1 / (std2 + 1e-6);
    const hSeg = s1.map((v, i) => v + alpha * s2[i]);
    const mh = hSeg.reduce((a, v) => a + v, 0) / winLen;
    for (let i = 0; i < winLen; i++) pulse[start + i] += hSeg[i] - mh;
  }
  return pulse;
}

function computeClientRppg(times, green, rgb) {
  if (!times || times.length < 15 || !green || green.length !== times.length) {
    return {
      bpm: null, spectral_peak_hz: null, snr: 0, coherence: 0, rppg_authenticity: null,
      provisional: true, waveform: (green || []).slice(-150), buffered_seconds: 0, reason: 'awaiting samples',
    };
  }
  const dur = times[times.length - 1] - times[0];
  if (dur < 1.5) {
    return {
      bpm: null, spectral_peak_hz: null, snr: 0, coherence: 0, rppg_authenticity: null,
      provisional: true, waveform: green.slice(-150), buffered_seconds: Number(dur.toFixed(2)),
      reason: `${dur.toFixed(1)}s / 1.5s min`,
    };
  }
  const fs = (times.length - 1) / dur;
  const sig = rgb && rgb.length === times.length ? posProjection(rgb, fs) : green;
  const mean = sig.reduce((a, b) => a + b, 0) / sig.length;
  const P = [];
  const freqs = [];
  const maxF = Math.min(4.0, 0.48 * fs);
  for (let f = 0.7; f <= maxF + 0.001; f += 0.05) {
    let re = 0;
    let im = 0;
    for (let i = 0; i < sig.length; i++) {
      const hann = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (sig.length - 1));
      const z = (sig[i] - mean) * hann;
      const ph = 2 * Math.PI * f * (times[i] - times[0]);
      re += z * Math.cos(ph);
      im += z * Math.sin(ph);
    }
    P.push(re * re + im * im);
    freqs.push(f);
  }
  if (P.length === 0) {
    return {
      bpm: null, spectral_peak_hz: null, snr: 0, coherence: 0, rppg_authenticity: null,
      provisional: true, waveform: green.slice(-150), buffered_seconds: Number(dur.toFixed(2)), reason: 'low fps',
    };
  }
  const totalP = P.reduce((a, b) => a + b, 0) + 1e-9;
  const peakIdx = P.indexOf(Math.max(...P));
  const peakHz = freqs[peakIdx];
  const snr = P[peakIdx] / (totalP / P.length);
  let bandSum = 0;
  for (let i = 0; i < freqs.length; i++) if (Math.abs(freqs[i] - peakHz) <= 0.15) bandSum += P[i];
  const coherence = Math.min(1, Math.max(0, bandSum / totalP));
  const stable = snr >= 2.2;
  const bpm = stable ? Math.round(peakHz * 60) : null;
  const snrNorm = Math.min(1, Math.max(0, (snr - 1.5) / 7.5));
  const auth = Number((0.55 * coherence + 0.45 * snrNorm).toFixed(3));
  const centered = sig.slice(-150).map((v) => v - mean);
  const maxAbs = Math.max(...centered.map(Math.abs)) || 1;
  return {
    bpm,
    spectral_peak_hz: stable ? Number(peakHz.toFixed(3)) : null,
    snr: Number(snr.toFixed(2)),
    coherence: Number(coherence.toFixed(3)),
    rppg_authenticity: auth,
    provisional: dur < 8.0,
    waveform: centered.map((v) => Number((v / maxAbs).toFixed(4))),
    buffered_seconds: Number(dur.toFixed(2)),
    reason: 'ok',
  };
}

function fuseClient(faceDetected, spatial, rppg, ocular, aiHistory) {
  if (!faceDetected) {
    return {
      verdict: 'No face detected',
      label: 'Awaiting subject',
      fusion_score: null,
      smoothed_ai_real: null,
      telemetry_band: 'insufficient',
      supporting_signals: [],
      missing_signals: ['Face landmarks', 'AI face crop', 'rPPG pulse buffer', 'Corneal highlights'],
      review_actions: ['Center a single face in even lighting within the capture frame.'],
      detail: 'No face detected. A blank frame or missing face is never treated as a deepfake.',
    };
  }

  const compression = spatial.compression_tier;
  const hasAi = spatial.trained_weights && spatial.ai_real_prob != null;
  if (!hasAi) {
    const supporting = [`Spatial texture (${compression}, Laplacian ${spatial.edge_variance.toFixed(1)})`];
    const missing = ['ViT AI model (loading…)'];
    if (rppg.rppg_authenticity != null) {
      supporting.push(`Hemodynamics (${rppg.bpm ?? '—'} BPM, coh ${rppg.coherence.toFixed(2)}${rppg.provisional ? ', provisional' : ''})`);
    } else {
      missing.push(`Hemodynamics (${rppg.reason})`);
    }
    if (ocular.ocular_authenticity != null) {
      supporting.push(`Ocular highlights (IoU ${ocular.eye_iou.toFixed(2)}, div ${ocular.divergence_deg.toFixed(1)}°)`);
    } else {
      missing.push('Paired corneal eye highlights');
    }
    return {
      verdict: 'Tracking active · loading AI classifier…',
      label: 'MediaPipe active · ViT ONNX downloading',
      fusion_score: null,
      smoothed_ai_real: null,
      telemetry_band: 'insufficient',
      supporting_signals: supporting,
      missing_signals: missing,
      review_actions: [],
      detail: 'Live face, forehead/cheek ROIs, ocular highlights, and rPPG are active while the 87 MB ViT model finishes loading.',
    };
  }
  const baseW = compression === 'c40' ? { spatial: 0.44, rppg: 0.28, ocular: 0.28 } : { spatial: 0.56, rppg: 0.22, ocular: 0.22 };
  const hist = [...(aiHistory || []).slice(-11), spatial.ai_real_prob];
  const smoothedAiReal = hist.reduce((a, b) => a + b, 0) / hist.length;

  const scores = { spatial: 0.85 * smoothedAiReal + 0.15 * (1 - spatial.heuristic_artifact) };
  const supporting = [`ViT AI (${Math.round(smoothedAiReal * 100)}% real · ${compression})`];
  const missing = [];

  if (rppg.rppg_authenticity != null) {
    scores.rppg = rppg.rppg_authenticity;
    supporting.push(`Hemodynamics (${rppg.bpm ?? '—'} BPM, coh ${rppg.coherence.toFixed(2)}${rppg.provisional ? ', provisional' : ''})`);
  } else {
    missing.push(`Hemodynamics (${rppg.reason})`);
  }
  if (ocular.ocular_authenticity != null) {
    scores.ocular = ocular.ocular_authenticity;
    supporting.push(`Ocular highlights (IoU ${ocular.eye_iou.toFixed(2)}, div ${ocular.divergence_deg.toFixed(1)}°)`);
  } else {
    missing.push('Paired corneal eye highlights');
  }

  const wSum = Object.keys(scores).reduce((s, k) => s + baseW[k], 0);
  let fusion = Object.keys(scores).reduce((s, k) => s + scores[k] * (baseW[k] / wSum), 0);

  let note = '';
  const aiPct = Math.round(smoothedAiReal * 100);
  if (smoothedAiReal <= 0.35) {
    const strongBio = (scores.rppg || 0) > 0.8 && (scores.ocular || 0) > 0.8;
    fusion = strongBio ? Math.max(0.45, Math.min(0.58, fusion)) : Math.min(fusion, 0.36);
  } else if (smoothedAiReal >= 0.65) {
    if (fusion < 0.46) {
      fusion = Math.max(fusion, 0.5);
      note = `ViT AI indicates ${aiPct}% real, but weak secondary channels lowered confidence.`;
    } else if (smoothedAiReal >= 0.72 && !((scores.rppg ?? 1) < 0.2 && (scores.ocular ?? 1) < 0.2)) {
      fusion = Math.max(fusion, 0.7);
    }
  }

  fusion = Number(Math.max(0, Math.min(1, fusion)).toFixed(3));
  const verdict = fusion >= 0.68 ? 'Verified: likely authentic' : fusion < 0.42 ? 'Flagged: likely deepfake' : 'Borderline: manual review';
  const reviewActions =
    verdict === 'Borderline: manual review'
      ? [
          'Inspect Blend salience & Noise residual heatmaps in Panel A for jawline/blending seams.',
          'Hold steady 8s in even front lighting and complete the Active Liveness check.',
          'For uploaded video: run Scan full video and export the Forensic Report (.json).',
        ]
      : [];

  return {
    verdict,
    label: `Browser AI + Multi-Modal Fusion ${fusion.toFixed(3)}`,
    fusion_score: fusion,
    smoothed_ai_real: Number(smoothedAiReal.toFixed(4)),
    telemetry_band: fusion >= 0.68 ? 'consistent' : fusion < 0.42 ? 'anomalous' : 'mixed',
    supporting_signals: supporting,
    missing_signals: missing,
    review_actions: reviewActions,
    detail: note || `In-browser ViT INT8 + MediaPipe across ${Object.keys(scores).length}/3 channels (${compression}).`,
  };
}

export async function analyzeFrameInBrowser(payload) {
  const t0 = performance.now();
  const { canvas, w, h, data } = await decodeImageToCanvas(payload.jpeg);
  const landmarker = await getLandmarker();
  const det = landmarker.detect(canvas);
  const faces = det.faceLandmarks || [];
  const faceDetected = faces.length > 0;

  const gray = new Float32Array(w * h);
  let lumaSum = 0;
  for (let i = 0; i < w * h; i++) {
    const g = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
    gray[i] = g;
    lumaSum += g;
  }
  const meanLuma = lumaSum / (w * h);

  let lapSum = 0;
  let lapSq = 0;
  let count = 0;
  const cols = 40;
  const rows = 6;
  const blendGrid = new Float32Array(cols * rows);
  const freqGrid = new Float32Array(cols * rows);
  const noiseGrid = new Float32Array(cols * rows);
  const cellCounts = new Int32Array(cols * rows);

  for (let y = 1; y < h - 1; y++) {
    const gy = Math.min(rows - 1, Math.floor((y * rows) / h));
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const lap = gray[idx - w] + gray[idx + w] + gray[idx - 1] + gray[idx + 1] - 4 * gray[idx];
      lapSum += lap;
      lapSq += lap * lap;
      count += 1;
      const gx = Math.min(cols - 1, Math.floor((x * cols) / w));
      const gIdx = gy * cols + gx;
      blendGrid[gIdx] += Math.abs(gray[idx + 1] - gray[idx - 1]) + Math.abs(gray[idx + w] - gray[idx - w]);
      freqGrid[gIdx] += Math.abs(lap);
      noiseGrid[gIdx] += Math.abs(gray[idx] - 0.25 * (gray[idx - 1] + gray[idx + 1] + gray[idx - w] + gray[idx + w]));
      cellCounts[gIdx] += 1;
    }
  }

  const lapMean = lapSum / Math.max(1, count);
  const edgeVariance = Math.max(0, lapSq / Math.max(1, count) - lapMean * lapMean);
  const normGrid = (arr) => {
    const out = new Array(cols * rows);
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i] / Math.max(1, cellCounts[i]);
      out[i] = v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const span = hi - lo || 1;
    return out.map((v) => Number(((v - lo) / span).toFixed(3)));
  };

  const compressionTier = meanLuma < 52 ? 'low light' : edgeVariance < 45 ? 'c40' : 'RAW / c23';
  const heuristicArtifact = Math.min(1, Math.max(0.05, 1 - Math.min(1, edgeVariance / 220)));

  let rois = null;
  let ocular = { eye_iou: null, divergence_deg: null, gaze_jitter: null, ocular_authenticity: null, overlays: null };
  let aiRes = { real_prob: null, fake_prob: null, ai_inference_ms: null };

  if (faceDetected) {
    rois = extractRois(faces[0]);
    ocular = analyzeOcularClient(gray, w, h, faces[0], payload.iris_history);
    if (_ortReady) {
      try {
        aiRes = await runVitOnFaceCrop(canvas, w, h, rois.face_bbox);
      } catch (err) {
        _lastError = `ViT run: ${err.message || err}`;
      }
    } else {
      getOrtSession().catch((err) => {
        _lastError = `ViT ONNX: ${err.message || err}`;
      });
    }
  }

  const artifactScore =
    aiRes.fake_prob != null
      ? Number((0.75 * aiRes.fake_prob + 0.25 * heuristicArtifact).toFixed(3))
      : Number(heuristicArtifact.toFixed(3));
  const spatial = {
    artifact_score: artifactScore,
    heuristic_artifact: Number(heuristicArtifact.toFixed(3)),
    spatial_authenticity: Number((1 - artifactScore).toFixed(3)),
    trained_weights: aiRes.fake_prob != null,
    ai_real_prob: aiRes.real_prob,
    ai_fake_prob: aiRes.fake_prob,
    ai_inference_ms: aiRes.ai_inference_ms,
    edge_variance: Number(edgeVariance.toFixed(2)),
    compression_tier: compressionTier,
    blockiness: 0.0,
    heatmaps: { blend: normGrid(blendGrid), frequency: normGrid(freqGrid), noise: normGrid(noiseGrid) },
  };

  const rppg = computeClientRppg(payload.times, payload.green, payload.rgb);
  const decision = fuseClient(faceDetected, spatial, rppg, ocular, payload.ai_history);

  return {
    face: faceDetected,
    latency_ms: Math.round(performance.now() - t0),
    rois,
    spatial,
    hemodynamics: rppg,
    ocular,
    decision,
  };
}

export async function analyzeBatchInBrowser(payload) {
  const t0 = performance.now();
  const frames = [];
  const aiReals = [];
  for (const item of payload.frames || []) {
    const res = await analyzeFrameInBrowser({ jpeg: item.jpeg, times: [], green: [] });
    if (res.spatial.ai_real_prob != null) aiReals.push(res.spatial.ai_real_prob);
    frames.push({
      time_s: Number((item.time_s || 0).toFixed(2)),
      face: res.face,
      ai_real_prob: res.spatial.ai_real_prob,
      artifact_score: res.spatial.artifact_score,
      compression_tier: res.spatial.compression_tier,
    });
  }
  const avg = aiReals.length > 0 ? Number((aiReals.reduce((a, b) => a + b, 0) / aiReals.length).toFixed(4)) : null;
  const verdict =
    avg == null
      ? 'No faces detected across sampled frames'
      : avg >= 0.68
        ? 'Verified: likely authentic'
        : avg < 0.42
          ? 'Flagged: likely deepfake'
          : 'Borderline: manual review';
  return {
    frames,
    faces_found: aiReals.length,
    avg_ai_real: avg,
    verdict,
    latency_ms: Math.round(performance.now() - t0),
  };
}
