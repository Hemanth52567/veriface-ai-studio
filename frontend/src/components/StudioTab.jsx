import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  INSPECTION_MODES,
  SCENARIOS,
  buildSimulatedHeatmap,
} from '../data/benchmarks';
import {
  HeatmapPlot,
  LiveOverlayCanvas,
  SyntheticSceneCanvas,
  WaveformPlot,
} from './CanvasPlots';

function computeClientCardiacPeak(times, green) {
  if (times.length < 80 || times[times.length - 1] - times[0] < 8) {
    return null;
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
  const peak = Math.max(...P);
  const avg = P.reduce((a, b) => a + b, 0) / P.length + 1e-6;
  if (peak <= 4.5 * avg) return null;
  const peakHz = freqs[P.indexOf(peak)];
  return { bpm: Math.round(peakHz * 60), peakHz: Number(peakHz.toFixed(2)) };
}

function getVerdictTone(verdict, telemetryBand) {
  if (!verdict) return '';
  if (verdict.startsWith('Verified') || verdict.startsWith('Authentic')) return '';
  if (verdict.startsWith('Blocked') || verdict.startsWith('Flagged') || verdict.startsWith('Suspected')) {
    return 'danger';
  }
  if (verdict.startsWith('Borderline') || verdict.startsWith('Collecting') || verdict.startsWith('No face')) {
    return 'warn';
  }
  if (telemetryBand === 'consistent') return '';
  if (telemetryBand === 'anomalous') return 'danger';
  return 'warn';
}

export default function StudioTab({ backendOnline, onStatusChange, onLatencySample }) {
  const [mode, setMode] = useState('sim');
  const [scenarioIdx, setScenarioIdx] = useState(0);
  const [inspectIdx, setInspectIdx] = useState(0);
  const [autoAnalyze, setAutoAnalyze] = useState(true);
  const [analyzing, setAnalyzing] = useState(false);

  const [badge, setBadge] = useState('SIMULATED');
  const [badgeTone, setBadgeTone] = useState('warn');
  const [videoDims, setVideoDims] = useState({ width: 640, height: 400 });

  const [spatialState, setSpatialState] = useState({
    score: '—',
    tag: 'Scenario model',
    info: 'Artifact estimate',
    heatmaps: null,
  });
  const [rppgState, setRppgState] = useState({
    score: '—',
    info: 'BPM · cardiac band 0.7–4.0 Hz',
    psd: 'Spectral peak: awaiting samples',
    waveform: [],
  });
  const [ocularState, setOcularState] = useState({
    score: '—',
    info: 'Scenario reflection divergence and gaze jitter.',
    overlays: null,
  });
  const [decision, setDecision] = useState({
    label: 'Decision',
    verdict: 'Awaiting analysis',
    detail: 'Select a scenario, or open camera / local video.',
    telemetryBand: null,
    supporting: [],
    missing: [],
    reviewActions: [],
  });
  const [rois, setRois] = useState(null);
  const [cameras, setCameras] = useState([]);
  const [selectedCamId, setSelectedCamId] = useState('');
  const [liveness, setLiveness] = useState({
    active: false,
    blinks: 0,
    turnDone: false,
    passed: false,
  });
  const [batchScan, setBatchScan] = useState({ running: false, data: null });
  const [lastPayload, setLastPayload] = useState(null);
  const [logs, setLogs] = useState(['Workspace ready. No media sent.']);

  const videoRef = useRef(null);
  const fileInputRef = useRef(null);
  const sampleCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const objectUrlRef = useRef(null);
  const rafRef = useRef(0);
  const genRef = useRef(0);
  const timesRef = useRef([]);
  const greenRef = useRef([]);
  const rgbRef = useRef([]);
  const irisHistRef = useRef([]);
  const aiHistRef = useRef([]);
  const roisRef = useRef(null);
  const lastVideoTimeRef = useRef(-1);
  const lastSamplePerfRef = useRef(0);
  const isCameraRef = useRef(false);
  const eyeClosedRef = useRef(false);
  const inFlightRef = useRef(false);
  const lastAnalyzeMsRef = useRef(0);
  const autoAnalyzeRef = useRef(true);
  const backendOnlineRef = useRef(backendOnline);

  useEffect(() => {
    autoAnalyzeRef.current = autoAnalyze;
  }, [autoAnalyze]);

  useEffect(() => {
    backendOnlineRef.current = backendOnline;
  }, [backendOnline]);

  const appendLog = useCallback((entry) => {
    const stamp = new Date().toLocaleTimeString([], { hour12: false });
    setLogs((prev) => [...prev.slice(-24), `[${stamp}] ${entry}`]);
  }, []);

  const stopMedia = useCallback(() => {
    genRef.current += 1;
    cancelAnimationFrame(rafRef.current);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    const v = videoRef.current;
    if (v) {
      v.pause();
      v.srcObject = null;
      v.removeAttribute('src');
      v.load();
    }
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    timesRef.current = [];
    greenRef.current = [];
    rgbRef.current = [];
    irisHistRef.current = [];
    aiHistRef.current = [];
    roisRef.current = null;
    lastVideoTimeRef.current = -1;
    lastSamplePerfRef.current = 0;
    isCameraRef.current = false;
    eyeClosedRef.current = false;
    inFlightRef.current = false;
    setRois(null);
    setLiveness({ active: false, blinks: 0, turnDone: false, passed: false });
    setBatchScan({ running: false, data: null });
  }, []);

  const runScenario = useCallback(
    (idx) => {
      stopMedia();
      setMode('sim');
      const sc = SCENARIOS[idx];
      const p = sc.scores.reduce((acc, s, k) => acc + s * sc.weights[k], 0);
      const simWave = Array.from({ length: 150 }, (_, n) =>
        sc.bpm
          ? Math.sin((n * 2 * Math.PI * sc.bpm) / 1800) + 0.17 * Math.sin(n * 0.6)
          : Math.sin(n * 23) * Math.cos(n * 0.93)
      );

      setBadge('SIMULATED');
      setBadgeTone('warn');
      setSpatialState({
        score: sc.artifact.toFixed(2),
        tag: 'Scenario model',
        info: `artifact · ${sc.compression}`,
        heatmaps: {
          blend: buildSimulatedHeatmap(0, sc.artifact),
          frequency: buildSimulatedHeatmap(1, sc.artifact),
          noise: buildSimulatedHeatmap(2, sc.artifact),
        },
      });
      setRppgState({
        score: sc.bpm ? String(sc.bpm) : '—',
        info: `BPM · scripted coherence ${sc.coherence}`,
        psd: sc.bpm
          ? `Simulated spectral peak: ${(sc.bpm / 60).toFixed(2)} Hz`
          : 'No stable simulated peak',
        waveform: simWave,
      });
      setOcularState({
        score: `${sc.divergence}°`,
        info: `Simulated divergence · reference 15° · scripted jitter ${sc.jitter}`,
        overlays: null,
      });
      setDecision({
        label: `Simulation / fusion ${p.toFixed(3)}`,
        verdict:
          p >= 0.7
            ? 'Verified: authentic'
            : p < 0.4
              ? 'Blocked: deepfake intrusion'
              : 'Borderline: manual review',
        detail: 'Scripted inputs only. Switch to Camera or Open video for live analysis.',
        telemetryBand: null,
        supporting: [
          `Spatial (${sc.compression})`,
          sc.bpm ? `rPPG (${sc.bpm} BPM)` : 'rPPG (absent)',
          `Ocular (${sc.divergence}° div)`,
        ],
        missing: [],
      });
      setLogs([
        `Spatial: ${sc.compression} · score ${sc.scores[0]}`,
        `Pulse: ${sc.bpm ? `${sc.bpm} BPM` : 'no stable peak'} · score ${sc.scores[1]}`,
        `Ocular: ${sc.divergence}° · score ${sc.scores[2]}`,
        `Weighted fusion: ${sc.weights.join(' / ')} → ${p.toFixed(3)}`,
      ]);
      onStatusChange('Simulated scenario · No live capture active');
    },
    [onStatusChange, stopMedia]
  );

  const refreshCameras = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter((d) => d.kind === 'videoinput');
      setCameras(cams);
      setSelectedCamId((prev) => {
        if (prev && cams.some((c) => c.deviceId === prev)) return prev;
        return cams[0]?.deviceId || '';
      });
    } catch {
      // Ignore device enumeration errors in restricted contexts
    }
  }, []);

  useEffect(() => {
    refreshCameras();
    const md = navigator.mediaDevices;
    if (md?.addEventListener) {
      md.addEventListener('devicechange', refreshCameras);
      return () => md.removeEventListener('devicechange', refreshCameras);
    }
  }, [refreshCameras]);

  useEffect(() => {
    runScenario(0);
    return () => stopMedia();
  }, [runScenario, stopMedia]);

  const analyzeFrameOnBackend = useCallback(
    async (isManual = false) => {
      const v = videoRef.current;
      if (!v || v.readyState < 2 || inFlightRef.current) return;
      const token = genRef.current;
      inFlightRef.current = true;
      if (isManual) setAnalyzing(true);

      try {
        const cap = document.createElement('canvas');
        cap.width = 480;
        cap.height = Math.max(1, Math.round((480 * v.videoHeight) / (v.videoWidth || 640)));
        cap.getContext('2d').drawImage(v, 0, 0, cap.width, cap.height);
        const jpeg = cap.toDataURL('image/jpeg', 0.82).split(',')[1];

        const resp = await fetch('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            jpeg,
            times: timesRef.current,
            green: greenRef.current,
            rgb: rgbRef.current,
            iris_history: irisHistRef.current,
            ai_history: aiHistRef.current,
          }),
          signal: AbortSignal.timeout(10000),
        });

        if (!resp.ok) {
          throw new Error(`API returned ${resp.status}`);
        }
        const d = await resp.json();
        if (token !== genRef.current) return;

        onLatencySample?.(d.latency_ms);
        setBadge(d.face ? 'LIVE TRACKED' : 'NO FACE');
        setBadgeTone(d.face ? '' : 'warn');

        if (d.rois) {
          roisRef.current = d.rois;
          setRois(d.rois);
        } else {
          roisRef.current = null;
          setRois(null);
        }

        if (d.ocular?.current_iris) {
          irisHistRef.current = [...irisHistRef.current.slice(-39), d.ocular.current_iris];
        }
        if (d.spatial?.ai_real_prob != null) {
          aiHistRef.current = [...aiHistRef.current.slice(-11), d.spatial.ai_real_prob];
        }

        const sp = d.spatial;
        const dec = d.decision;
        const effectiveReal = dec?.smoothed_ai_real ?? sp.ai_real_prob;
        const aiText =
          sp.trained_weights && effectiveReal != null
            ? `ViT AI ${(effectiveReal * 100).toFixed(0)}% real (${sp.ai_inference_ms}ms) · `
            : '';
        setSpatialState({
          score: sp.artifact_score.toFixed(2),
          tag: sp.trained_weights
            ? `ViT AI · ${sp.compression_tier} · ${d.latency_ms} ms`
            : `${sp.compression_tier} · ${d.latency_ms} ms`,
          info: `${aiText}Laplacian ${sp.edge_variance.toFixed(1)} · blockiness ${sp.blockiness.toFixed(2)}`,
          heatmaps: sp.heatmaps,
        });

        const hm = d.hemodynamics;
        if (hm) {
          setRppgState((prev) => ({
            score: hm.bpm ? String(hm.bpm) : hm.buffered_seconds >= 1.5 ? '—' : prev.score,
            info: hm.bpm
              ? `BPM · POS coherence ${hm.coherence.toFixed(2)} · SNR ${hm.snr.toFixed(1)}${hm.provisional ? ' (provisional)' : ''}`
              : hm.buffered_seconds >= 1.5
                ? `No strong cardiac peak · SNR ${hm.snr.toFixed(1)} (${hm.buffered_seconds.toFixed(1)} s)`
                : `Buffering skin ROI signal (${hm.reason || `${hm.buffered_seconds.toFixed(1)} s / 1.5 s min`})`,
            psd: hm.spectral_peak_hz
              ? `Welch peak: ${hm.spectral_peak_hz.toFixed(3)} Hz (${hm.buffered_seconds.toFixed(1)} s)`
              : `Collecting cardiac band (${hm.buffered_seconds.toFixed(1)} s / 8.0 s full)`,
            waveform: hm.waveform?.length > 4 ? hm.waveform : prev.waveform,
          }));
        }

        const oc = d.ocular;
        setOcularState({
          score: oc?.eye_iou != null ? oc.eye_iou.toFixed(3) : '—',
          info:
            oc?.eye_iou != null
              ? `Highlight IoU · div ${oc.divergence_deg?.toFixed(1) ?? '—'}°` +
                (oc.gaze_jitter != null ? ` · jitter ${oc.gaze_jitter.toFixed(2)}` : '')
              : d.face
                ? 'No paired corneal reflections detected in eye patches.'
                : 'Awaiting face landmarks for ocular reflection measurement.',
          overlays: oc?.overlays || null,
        });

        setDecision({
          label: dec.label,
          verdict: dec.verdict,
          detail: dec.detail,
          telemetryBand: dec.telemetry_band || null,
          supporting: dec.supporting_signals || [],
          missing: dec.missing_signals || [],
          reviewActions: dec.review_actions || [],
        });
        setLastPayload(d);

        if (oc?.ear != null) {
          const closedNow = oc.ear < 0.21;
          const blinkJustHappened = eyeClosedRef.current && !closedNow;
          eyeClosedRef.current = closedNow;
          const turnedNow = oc.head_yaw != null && Math.abs(oc.head_yaw) > 0.11;
          setLiveness((prev) => {
            if (!prev.active || prev.passed) return prev;
            const blinks = prev.blinks + (blinkJustHappened ? 1 : 0);
            const turnDone = prev.turnDone || turnedNow;
            const passed = blinks >= 2 && turnDone;
            return { ...prev, blinks, turnDone, passed };
          });
        }

        if (isManual) {
          appendLog(
            `Snapshot: face=${d.face} · ${d.latency_ms}ms · verdict="${dec.verdict}"`
          );
        }
      } catch (err) {
        if (token === genRef.current && isManual) {
          appendLog(`Analysis error: ${err.message}`);
        }
      } finally {
        inFlightRef.current = false;
        if (isManual) setAnalyzing(false);
      }
    },
    [appendLog, onLatencySample]
  );

  const liveLoop = useCallback(
    (token) => {
      if (token !== genRef.current) return;
      const v = videoRef.current;
      const sampleCanvas = sampleCanvasRef.current;
      const now = performance.now();

      const shouldSample =
        v &&
        sampleCanvas &&
        v.readyState >= 2 &&
        (isCameraRef.current
          ? now - lastSamplePerfRef.current >= 30
          : v.currentTime !== lastVideoTimeRef.current);

      if (shouldSample) {
        let t;
        if (isCameraRef.current) {
          t = now / 1000;
          lastSamplePerfRef.current = now;
        } else {
          t = v.currentTime;
          if (lastVideoTimeRef.current >= 0 && (t < lastVideoTimeRef.current - 0.1 || t - lastVideoTimeRef.current > 0.8)) {
            timesRef.current = [];
            greenRef.current = [];
            rgbRef.current = [];
          }
          lastVideoTimeRef.current = t;
        }

        const sx = sampleCanvas.getContext('2d', { willReadFrequently: true });
        sx.drawImage(v, 0, 0, 160, 100);

        const activeRois = roisRef.current;
        const boxes = activeRois
          ? [activeRois.forehead, activeRois.left_cheek, activeRois.right_cheek].map((b) => [
              Math.max(0, Math.floor(b[0] * 160)),
              Math.max(0, Math.floor(b[1] * 100)),
              Math.max(2, Math.floor(b[2] * 160)),
              Math.max(2, Math.floor(b[3] * 100)),
            ])
          : [
              [72, 25, 14, 8],
              [57, 52, 14, 8],
              [89, 52, 14, 8],
            ];

        let rAcc = 0;
        let gAcc = 0;
        let bAcc = 0;
        let count = 0;
        for (const [bx, by, bw, bh] of boxes) {
          const d = sx.getImageData(bx, by, Math.min(bw, 160 - bx), Math.min(bh, 100 - by)).data;
          for (let i = 0; i < d.length; i += 4) {
            rAcc += d[i];
            gAcc += d[i + 1];
            bAcc += d[i + 2];
            count += 1;
          }
        }

        if (count > 0) {
          timesRef.current.push(t);
          greenRef.current.push(gAcc / count);
          rgbRef.current.push([rAcc / count, gAcc / count, bAcc / count]);

          while (
            timesRef.current.length > 450 ||
            t - timesRef.current[0] > 12.0
          ) {
            timesRef.current.shift();
            greenRef.current.shift();
            rgbRef.current.shift();
          }

          if (timesRef.current.length % 4 === 0) {
            const buffered = t - timesRef.current[0];
            if (!backendOnlineRef.current) {
              const est = computeClientCardiacPeak(timesRef.current, greenRef.current);
              setRppgState({
                score: est ? String(est.bpm) : '—',
                info: est
                  ? 'BPM-equivalent · client DFT fallback'
                  : 'Collecting cardiac-band samples',
                psd: est
                  ? `Client peak: ${est.peakHz} Hz (${buffered.toFixed(1)} s)`
                  : `Buffered ${buffered.toFixed(1)} s / 8.0 s required`,
                waveform: greenRef.current.slice(-150),
              });
            } else if (buffered < 1.5) {
              setRppgState((prev) => ({
                ...prev,
                psd: `Buffering skin ROI signal: ${buffered.toFixed(1)} s / 1.5 s min`,
                waveform: greenRef.current.slice(-150),
              }));
            }
          }
        }

        if (
          backendOnlineRef.current &&
          autoAnalyzeRef.current &&
          !inFlightRef.current &&
          now - lastAnalyzeMsRef.current >= 550
        ) {
          lastAnalyzeMsRef.current = now;
          analyzeFrameOnBackend(false);
        }
      }
      rafRef.current = requestAnimationFrame(() => liveLoop(token));
    },
    [analyzeFrameOnBackend]
  );

  const startLiveMedia = async (file, overrideDeviceId = null) => {
    stopMedia();
    const token = genRef.current;
    const v = videoRef.current;
    try {
      if (file) {
        const url = URL.createObjectURL(file);
        objectUrlRef.current = url;
        v.src = url;
      } else {
        const devId = overrideDeviceId ?? selectedCamId;
        const videoConstraint = devId ? { deviceId: { exact: devId } } : true;
        const s = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false });
        if (token !== genRef.current) {
          s.getTracks().forEach((tr) => tr.stop());
          return;
        }
        streamRef.current = s;
        v.srcObject = s;
        refreshCameras();
      }

      await v.play();
      if (token !== genRef.current) return;

      isCameraRef.current = !file;
      lastSamplePerfRef.current = 0;
      lastVideoTimeRef.current = -1;

      setVideoDims({
        width: v.videoWidth || 640,
        height: v.videoHeight || 400,
      });
      setMode('live');
      setBadge(backendOnline ? 'LIVE STREAM' : 'LOCAL OFFLINE');
      setBadgeTone(backendOnline ? '' : 'warn');
      setSpatialState({
        score: '—',
        tag: backendOnline ? 'Awaiting frame' : 'Backend offline',
        info: backendOnline ? 'Waiting for first frame analysis' : 'Start FastAPI backend for spatial forensics',
        heatmaps: null,
      });
      setRppgState({
        score: '—',
        info: 'Sampling forehead & cheek ROIs',
        psd: 'Buffering skin ROI signal...',
        waveform: [],
      });
      setOcularState({
        score: '—',
        info: backendOnline ? 'Waiting for eye-patch highlight lock' : 'Requires FastAPI backend',
        overlays: null,
      });
      setDecision({
        label: 'Live capture',
        verdict: 'Collecting evidence',
        detail: backendOnline
          ? 'Center your face; ViT AI + MediaPipe track spatial, rPPG, and corneal highlights.'
          : 'Backend offline — running client-side green-channel rPPG fallback only.',
        telemetryBand: 'insufficient',
        supporting: [],
        missing: ['1.5s cardiac buffer'],
      });
      onStatusChange(file ? `Playing local video (${file.name})` : 'Live camera active · Reset to release');
      appendLog(file ? `Opened local video: ${file.name}` : 'Camera stream opened locally.');
      rafRef.current = requestAnimationFrame(() => liveLoop(token));
    } catch (err) {
      if (token === genRef.current) {
        runScenario(scenarioIdx);
        appendLog(`${err.name || 'Error'}: capture unavailable (${err.message}).`);
      }
    }
  };

  const scanFullVideo = async () => {
    const v = videoRef.current;
    if (!v || !v.duration || !Number.isFinite(v.duration) || batchScan.running) return;
    setBatchScan({ running: true, data: null });
    const wasPaused = v.paused;
    v.pause();
    const prevTime = v.currentTime;

    try {
      const ratios = [0.1, 0.26, 0.42, 0.58, 0.74, 0.9];
      const frames = [];
      const cap = document.createElement('canvas');
      cap.width = 480;
      cap.height = Math.max(1, Math.round((480 * v.videoHeight) / (v.videoWidth || 640)));
      const ctx = cap.getContext('2d');

      for (const r of ratios) {
        const targetTime = Math.max(0, Math.min(v.duration - 0.05, v.duration * r));
        await new Promise((resolve) => {
          const onSeeked = () => {
            v.removeEventListener('seeked', onSeeked);
            resolve();
          };
          v.addEventListener('seeked', onSeeked);
          v.currentTime = targetTime;
        });
        ctx.drawImage(v, 0, 0, cap.width, cap.height);
        frames.push({
          time_s: targetTime,
          jpeg: cap.toDataURL('image/jpeg', 0.82).split(',')[1],
        });
      }

      const resp = await fetch('/api/analyze/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frames }),
        signal: AbortSignal.timeout(30000),
      });
      if (!resp.ok) throw new Error(`Batch API returned ${resp.status}`);
      const data = await resp.json();
      setBatchScan({ running: false, data });
      appendLog(
        `Multi-frame scan (${data.faces_found}/6 faces): avg ${data.avg_ai_real != null ? `${(data.avg_ai_real * 100).toFixed(0)}% real` : 'N/A'} → ${data.verdict}`
      );
    } catch (err) {
      setBatchScan({ running: false, data: null });
      appendLog(`Batch scan error: ${err.message}`);
    } finally {
      v.currentTime = prevTime;
      if (!wasPaused) v.play().catch(() => {});
    }
  };

  const exportReport = () => {
    const report = {
      generated_at: new Date().toISOString(),
      mode,
      decision,
      spatial: spatialState,
      hemodynamics: {
        score: rppgState.score,
        info: rppgState.info,
        psd: rppgState.psd,
      },
      ocular: {
        score: ocularState.score,
        info: ocularState.info,
      },
      liveness: liveness.active ? liveness : null,
      batch_video_scan: batchScan.data || null,
      raw_backend_snapshot: lastPayload || null,
    };
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `veriface-report-${Date.now()}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    appendLog('Exported forensic report (.json).');
  };

  const activeHeatmap =
    spatialState.heatmaps?.[
      inspectIdx === 0 ? 'blend' : inspectIdx === 1 ? 'frequency' : 'noise'
    ] || null;

  return (
    <section id="studio" className="grid">
      <div className="stack">
        <article className="card">
          <div className="spread">
            <h2>Capture monitor</h2>
            <span className={`tag ${badgeTone}`}>{badge}</span>
          </div>

          <div className="stage">
            <video
              ref={videoRef}
              playsInline
              muted
              hidden={mode !== 'live'}
              onEnded={() => {
                if (mode === 'live') {
                  cancelAnimationFrame(rafRef.current);
                  if (backendOnlineRef.current && timesRef.current.length >= 15) {
                    analyzeFrameOnBackend(false);
                  }
                  onStatusChange('Video ended · last measurements retained until reset');
                }
              }}
            />
            {mode === 'sim' ? (
              <SyntheticSceneCanvas active={mode === 'sim'} />
            ) : (
              <LiveOverlayCanvas
                rois={rois}
                ocularOverlays={ocularState.overlays}
                videoDims={videoDims}
              />
            )}
            <canvas ref={sampleCanvasRef} width={160} height={100} hidden />
          </div>

          <div className="row spread">
            <label className="label">
              Scenario
              <select
                value={scenarioIdx}
                onChange={(e) => {
                  const next = Number(e.target.value);
                  setScenarioIdx(next);
                  runScenario(next);
                }}
              >
                {SCENARIOS.map((s, idx) => (
                  <option key={s.name} value={idx}>
                    {s.name}
                  </option>
                ))}
              </select>
            </label>

            {mode === 'live' && (
              <label className="toggle">
                <input
                  type="checkbox"
                  checked={autoAnalyze}
                  onChange={(e) => setAutoAnalyze(e.target.checked)}
                />
                Auto-analyze live stream
              </label>
            )}
          </div>

          <div className="row" style={{ marginTop: 10 }}>
            <button className="primary" onClick={() => runScenario(scenarioIdx)}>
              Run scenario
            </button>
            <button onClick={() => startLiveMedia(null)}>Camera</button>
            {cameras.length > 0 && (
              <select
                aria-label="Camera device"
                value={selectedCamId}
                onChange={(e) => {
                  const nextId = e.target.value;
                  setSelectedCamId(nextId);
                  if (mode === 'live' && isCameraRef.current) {
                    startLiveMedia(null, nextId);
                  }
                }}
              >
                {cameras.map((cam, idx) => (
                  <option key={cam.deviceId || idx} value={cam.deviceId}>
                    {cam.label || `Camera ${idx + 1}`}
                  </option>
                ))}
              </select>
            )}
            <label className="file">
              Open video
              <input
                ref={fileInputRef}
                type="file"
                accept="video/*"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) startLiveMedia(f);
                }}
              />
            </label>
            {mode === 'live' && (
              <>
                <button
                  disabled={analyzing || !backendOnline}
                  onClick={() => analyzeFrameOnBackend(true)}
                >
                  {analyzing ? 'Analyzing…' : 'Analyze snapshot'}
                </button>
                {isCameraRef.current ? (
                  <button
                    disabled={!backendOnline}
                    onClick={() =>
                      setLiveness({ active: true, blinks: 0, turnDone: false, passed: false })
                    }
                  >
                    {liveness.passed ? 'Liveness ✓' : liveness.active ? 'Liveness active…' : 'Liveness check'}
                  </button>
                ) : (
                  <button
                    disabled={batchScan.running || !backendOnline}
                    onClick={scanFullVideo}
                  >
                    {batchScan.running ? 'Scanning video…' : 'Scan full video'}
                  </button>
                )}
              </>
            )}
            <button onClick={exportReport}>Export report</button>
            <button
              onClick={() => {
                runScenario(scenarioIdx);
                appendLog('Reset. Capture released.');
              }}
            >
              Reset
            </button>
          </div>

          <div className={`verdict ${getVerdictTone(decision.verdict, decision.telemetryBand)}`} aria-live="polite">
            <small>{decision.label}</small>
            <strong>{decision.verdict}</strong>
            <span className="foot">{decision.detail}</span>
            {(decision.supporting.length > 0 || decision.missing.length > 0) && (
              <div className="pills">
                {decision.supporting.map((s) => (
                  <span key={s} className="pill">
                    ✓ {s}
                  </span>
                ))}
                {decision.missing.map((m) => (
                  <span key={m} className="pill missing">
                    ○ Missing: {m}
                  </span>
                ))}
              </div>
            )}
            {decision.reviewActions?.length > 0 && (
              <ul style={{ margin: '8px 0 0', paddingLeft: 18, fontSize: 12, color: 'var(--amber)' }}>
                {decision.reviewActions.map((act, i) => (
                  <li key={i}>{act}</li>
                ))}
              </ul>
            )}
            {liveness.active && (
              <div className="pills" style={{ marginTop: 8 }}>
                <span className={`pill ${liveness.passed ? '' : 'missing'}`}>
                  {liveness.passed
                    ? '✓ Active Liveness Passed'
                    : `Liveness: Blinks ${Math.min(2, liveness.blinks)}/2 · Head turn ${liveness.turnDone ? '✓' : 'left/right'}`}
                </span>
              </div>
            )}
            {batchScan.data && (
              <div style={{ marginTop: 10 }}>
                <small>
                  Multi-frame scan ({batchScan.data.faces_found}/6 faces · avg{' '}
                  {batchScan.data.avg_ai_real != null
                    ? `${(batchScan.data.avg_ai_real * 100).toFixed(0)}% real`
                    : 'N/A'}
                  ): {batchScan.data.verdict}
                </small>
                <div style={{ display: 'flex', gap: 4, marginTop: 6 }}>
                  {batchScan.data.frames.map((fr, idx) => (
                    <div
                      key={idx}
                      title={`${fr.time_s}s: ${fr.ai_real_prob != null ? `${(fr.ai_real_prob * 100).toFixed(0)}% real` : 'no face'}`}
                      style={{
                        flex: 1,
                        height: 8,
                        borderRadius: 4,
                        background:
                          fr.ai_real_prob == null
                            ? '#293943'
                            : fr.ai_real_prob >= 0.68
                              ? 'var(--mint)'
                              : fr.ai_real_prob < 0.42
                                ? 'var(--red)'
                                : 'var(--amber)',
                      }}
                    />
                  ))}
                </div>
              </div>
            )}
          </div>
        </article>

        <article className="card">
          <h2>Evidence log</h2>
          <ol className="log">
            {logs.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ol>
        </article>
      </div>

      <div className="stack">
        <article className="card">
          <div className="spread">
            <span className="eyebrow a">A / Spatial</span>
            <span className="tag">{spatialState.tag}</span>
          </div>
          <h2>Texture &amp; compression</h2>
          <output className="score a">{spatialState.score}</output>
          <span className="foot">{spatialState.info}</span>
          <div style={{ marginTop: 8 }}>
            <label className="label">
              Inspection
              <select
                value={inspectIdx}
                onChange={(e) => setInspectIdx(Number(e.target.value))}
              >
                {INSPECTION_MODES.map((m, idx) => (
                  <option key={m} value={idx}>
                    {m}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <HeatmapPlot grid={activeHeatmap} />
        </article>

        <article className="card">
          <span className="eyebrow b">B / Hemodynamics</span>
          <h2>Pulse signal</h2>
          <div>
            <output className="score b">{rppgState.score}</output>
            <span className="foot">{rppgState.info}</span>
          </div>
          <WaveformPlot samples={rppgState.waveform} />
          <span className="foot">{rppgState.psd}</span>
        </article>

        <article className="card">
          <span className="eyebrow c">C / Ocular</span>
          <h2>Eye-highlight consistency</h2>
          <output className="score c">{ocularState.score}</output>
          <p className="foot">{ocularState.info}</p>
        </article>
      </div>
    </section>
  );
}
