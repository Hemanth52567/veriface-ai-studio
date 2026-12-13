import React, { useState } from 'react';
import {
  ABLATION_STAGES,
  BENCHMARK_DATASETS,
  BENCHMARK_SERIES,
} from '../data/benchmarks';

export default function BenchmarksTab({ lastLatencyMs }) {
  const [seriesIdx, setSeriesIdx] = useState(0);
  const [ablationIdx, setAblationIdx] = useState(3);

  const selectedSeries = BENCHMARK_SERIES[seriesIdx];
  const stage = ABLATION_STAGES[ablationIdx];

  return (
    <section id="bench" className="grid">
      <article className="card">
        <small>Specification / not measured</small>
        <h2>Dataset F1 targets</h2>
        <p>
          Targets are not evaluation results. Illustrative baselines are kept separate.
        </p>

        <label className="label">
          Series
          <select
            value={seriesIdx}
            onChange={(e) => setSeriesIdx(Number(e.target.value))}
          >
            {BENCHMARK_SERIES.map((s, i) => (
              <option key={s.label} value={i}>
                {s.label}
              </option>
            ))}
          </select>
        </label>

        <table>
          <thead>
            <tr>
              <th>Dataset</th>
              <th>F1</th>
              <th>0 to 1</th>
            </tr>
          </thead>
          <tbody>
            {selectedSeries.values.map((val, idx) => (
              <tr key={BENCHMARK_DATASETS[idx]}>
                <td>{BENCHMARK_DATASETS[idx]}</td>
                <td>{val.toFixed(3)}</td>
                <td style={{ width: '30%' }}>
                  <div className="track">
                    <i style={{ width: `${val * 100}%` }} />
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        <p className="foot">
          The five targets average 0.9512. Use these targets to calibrate future trained weights.
        </p>
      </article>

      <article className="card">
        <small>FF++ c40 / projected ablation</small>
        <h2>Contribution by stage</h2>
        <p>
          Move through the proposed multi-modal pipeline stages.
        </p>
        <input
          aria-label="Ablation stage"
          type="range"
          min={0}
          max={ABLATION_STAGES.length - 1}
          value={ablationIdx}
          onChange={(e) => setAblationIdx(Number(e.target.value))}
        />
        <p style={{ color: 'var(--ink)', fontFamily: 'ui-monospace, monospace' }}>
          {stage.label} · F1 {stage.f1.toFixed(3)}
        </p>

        <hr />

        <h2>Performance budget</h2>
        <p>
          Specification targets: ~34 FPS and &lt;120 ms per frame on an RTX 3060.
        </p>
        <p className="foot">
          Last measured local backend latency:{' '}
          <strong>{lastLatencyMs != null ? `${lastLatencyMs} ms` : 'No live frame analyzed yet'}</strong>
        </p>
      </article>
    </section>
  );
}
