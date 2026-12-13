export const SCENARIOS = [
  {
    name: 'Authentic onboarding',
    artifact: 0.07,
    compression: 'RAW / c23',
    bpm: 72,
    coherence: 0.94,
    divergence: 2.1,
    jitter: 0.86,
    scores: [0.95, 0.96, 0.93],
    weights: [0.33, 0.34, 0.33],
  },
  {
    name: 'Face-swap attack',
    artifact: 0.88,
    compression: 'RAW / c23',
    bpm: 0,
    coherence: 0.11,
    divergence: 23.5,
    jitter: 0.09,
    scores: [0.14, 0.07, 0.06],
    weights: [0.33, 0.34, 0.33],
  },
  {
    name: 'Heavy c40 compression',
    artifact: 0.61,
    compression: 'c40',
    bpm: 0,
    coherence: 0.22,
    divergence: 18.9,
    jitter: 0.18,
    scores: [0.47, 0.19, 0.21],
    weights: [0.22, 0.40, 0.38],
  },
  {
    name: 'Low light / occlusion',
    artifact: 0.34,
    compression: 'low light',
    bpm: 68,
    coherence: 0.63,
    divergence: 9.4,
    jitter: 0.55,
    scores: [0.58, 0.71, 0.66],
    weights: [0.33, 0.34, 0.33],
  },
];

export const INSPECTION_MODES = ['Blend salience', 'Frequency pattern', 'Noise residual'];

export const BENCHMARK_DATASETS = [
  'FF++ RAW/c23',
  'FF++ c40',
  'Celeb-DF',
  'DFDC',
  'WildDeepfake',
];

export const BENCHMARK_SERIES = [
  { label: 'VeriFace target', values: [0.982, 0.948, 0.955, 0.939, 0.932] },
  { label: 'Spatial baseline · illustrative', values: [0.912, 0.642, 0.731, 0.705, 0.688] },
  { label: 'rPPG baseline · illustrative', values: [0.804, 0.78, 0.772, 0.746, 0.759] },
];

export const ABLATION_STAGES = [
  { label: 'Spatial only', f1: 0.642 },
  { label: '+ Hemodynamics', f1: 0.815 },
  { label: '+ Corneal reflection', f1: 0.891 },
  { label: '+ Gaze jitter', f1: 0.948 },
];

export function buildSimulatedHeatmap(modeIndex, artifactScore) {
  const vals = [];
  for (let j = 0; j < 6; j++) {
    for (let i = 0; i < 40; i++) {
      let z = 0;
      if (modeIndex === 0) {
        z = Math.exp(-(((i - 20) ** 2) / 75 + ((j - 3) ** 2) / 6));
      } else if (modeIndex === 1) {
        z = (1 + Math.cos(i * 1.4)) / 2;
      } else {
        z = Math.abs(Math.sin(i * 41 + j * 73));
      }
      vals.push(Math.min(1, Math.max(0, 0.08 + z * artifactScore)));
    }
  }
  return vals;
}
