// Pure client-side Canvas + DSP forensic analyzer for standalone GitHub Pages deployment

function decodeImageToCanvas(jpegB64) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const w = Math.min(320, img.width || 320);
      const h = Math.max(1, Math.round((w * (img.height || 240)) / (img.width || 320)));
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

function computeClientRppg(times, green) {
  if (!times || times.length < 15 || !green || green.length !== times.length) {
    return {
      bpm: null,
      spectral_peak_hz: null,
      snr: 0,
      coherence: 0,
      rppg_authenticity: null,
      provisional: true,
      waveform: (green || []).slice(-150),
      buffered_seconds: times && times.length >= 2 ? Number((times[times.length - 1] - times[0]).toFixed(2)) : 0,
      reason: 'awaiting samples',
    };
  }
  const dur = times[times.length - 1] - times[0];
  if (dur < 1.5) {
    return {
      bpm: null,
      spectral_peak_hz: null,
      snr: 0,
      coherence: 0,
      rppg_authenticity: null,
      provisional: true,
      waveform: green.slice(-150),
      buffered_seconds: Number(dur.toFixed(2)),
      reason: `${dur.toFixed(1)}s / 1.5s min`,
    };
  }

  const mean = green.reduce((a, b) => a + b, 0) / green.length;
  const P = [];
  const freqs = [];
  for (let f = 0.7; f <= 4.001; f += 0.05) {
    let re = 0;
    let im = 0;
    for (let i = 0; i < green.length; i++) {
      const hann = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (green.length - 1));
      const z = (green[i] - mean) * hann;
      const ph = 2 * Math.PI * f * (times[i] - times[0]);
      re += z * Math.cos(ph);
      im += z * Math.sin(ph);
    }
    P.push(re * re + im * im);
    freqs.push(f);
  }

  const totalP = P.reduce((a, b) => a + b, 0) + 1e-9;
  const meanP = totalP / P.length;
  const peakIdx = P.indexOf(Math.max(...P));
  const peakPower = P[peakIdx];
  const peakHz = freqs[peakIdx];
  const snr = peakPower / meanP;

  let bandSum = 0;
  for (let i = 0; i < freqs.length; i++) {
    if (Math.abs(freqs[i] - peakHz) <= 0.15) bandSum += P[i];
  }
  const coherence = Math.min(1, Math.max(0, bandSum / totalP));
  const stable = snr >= 2.2;
  const bpm = stable ? Math.round(peakHz * 60) : null;
  const snrNorm = Math.min(1, Math.max(0, (snr - 1.5) / 7.5));
  const auth = Number((0.55 * coherence + 0.45 * snrNorm).toFixed(3));

  const centered = green.slice(-150).map((v) => v - mean);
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

export async function analyzeFrameInBrowser(payload) {
  const t0 = performance.now();
  const { w, h, data } = await decodeImageToCanvas(payload.jpeg);

  // Grayscale buffer
  const gray = new Float32Array(w * h);
  let lumaSum = 0;
  for (let i = 0; i < w * h; i++) {
    const g = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
    gray[i] = g;
    lumaSum += g;
  }
  const meanLuma = lumaSum / (w * h);

  // Laplacian variance & 40x6 grids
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
      const lap =
        gray[idx - w] + gray[idx + w] + gray[idx - 1] + gray[idx + 1] - 4 * gray[idx];
      lapSum += lap;
      lapSq += lap * lap;
      count += 1;

      const gx = Math.min(cols - 1, Math.floor((x * cols) / w));
      const gIdx = gy * cols + gx;
      const grad = Math.abs(gray[idx + 1] - gray[idx - 1]) + Math.abs(gray[idx + w] - gray[idx - w]);
      blendGrid[gIdx] += grad;
      freqGrid[gIdx] += Math.abs(lap);
      noiseGrid[gIdx] += Math.abs(gray[idx] - 0.25 * (gray[idx - 1] + gray[idx + 1] + gray[idx - w] + gray[idx + w]));
      cellCounts[gIdx] += 1;
    }
  }

  const lapMean = lapSum / Math.max(1, count);
  const edgeVariance = Math.max(0, lapSq / Math.max(1, count) - lapMean * lapMean);

  const normalizeGrid = (arr) => {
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

  const compressionTier =
    meanLuma < 52 ? 'low light' : edgeVariance < 45 ? 'c40' : 'RAW / c23';
  const artifactScore = Number(Math.min(1, Math.max(0.05, 1 - Math.min(1, edgeVariance / 220))).toFixed(3));
  const spatialAuth = Number((1 - artifactScore).toFixed(3));

  const rppg = computeClientRppg(payload.times, payload.green);

  const supporting = [`Spatial texture (${compressionTier}, Laplacian ${edgeVariance.toFixed(1)})`];
  const missing = ['Server Dual-ViT weights (browser-only mode)', 'MediaPipe iris landmarks'];
  if (rppg.rppg_authenticity != null) {
    supporting.push(`Hemodynamics (${rppg.bpm ?? '—'} BPM-eq, coh ${rppg.coherence.toFixed(2)})`);
  } else {
    missing.push(`Hemodynamics (${rppg.reason})`);
  }

  const latencyMs = Math.round(performance.now() - t0);

  return {
    face: true,
    latency_ms: latencyMs,
    rois: null,
    spatial: {
      artifact_score: artifactScore,
      spatial_authenticity: spatialAuth,
      trained_weights: false,
      edge_variance: Number(edgeVariance.toFixed(2)),
      compression_tier: compressionTier,
      blockiness: 0.0,
      heatmaps: {
        blend: normalizeGrid(blendGrid),
        frequency: normalizeGrid(freqGrid),
        noise: normalizeGrid(noiseGrid),
      },
    },
    hemodynamics: rppg,
    ocular: {
      eye_iou: null,
      divergence_deg: null,
      gaze_jitter: null,
      ocular_authenticity: null,
      overlays: null,
    },
    decision: {
      verdict: 'Browser telemetry only (no server AI)',
      label: `Browser DSP · spatial ${spatialAuth.toFixed(2)}`,
      fusion_score: spatialAuth,
      telemetry_band: 'mixed',
      supporting_signals: supporting,
      missing_signals: missing,
      review_actions: [
        'GitHub Pages runs 100% client-side in your browser; run locally for Dual-ViT FP32 AI + MediaPipe.',
      ],
      detail: 'Running in-browser Laplacian + rPPG DSP analysis (no data leaves your device).',
    },
  };
}

export async function analyzeBatchInBrowser(payload) {
  const t0 = performance.now();
  const frames = [];
  for (const item of payload.frames || []) {
    const res = await analyzeFrameInBrowser({ jpeg: item.jpeg, times: [], green: [] });
    frames.push({
      time_s: Number((item.time_s || 0).toFixed(2)),
      face: true,
      ai_real_prob: res.spatial.spatial_authenticity,
      artifact_score: res.spatial.artifact_score,
      compression_tier: res.spatial.compression_tier,
    });
  }
  const avg =
    frames.length > 0
      ? Number((frames.reduce((a, b) => a + b.ai_real_prob, 0) / frames.length).toFixed(4))
      : null;
  return {
    frames,
    faces_found: frames.length,
    avg_ai_real: avg,
    verdict: 'Browser DSP timeline scan complete',
    latency_ms: Math.round(performance.now() - t0),
  };
}
