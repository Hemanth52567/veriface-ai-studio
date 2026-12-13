import React from 'react';

const REFERENCES = [
  {
    id: '[1]',
    authors: 'Rössler et al.',
    title: 'FaceForensics++: Learning to Detect Manipulated Facial Images',
    url: 'https://arxiv.org/abs/1901.08971',
    note: 'Benchmark, manipulation families and compression evaluation (RAW/c23 vs c40).',
  },
  {
    id: '[2]',
    authors: 'Li et al.',
    title: 'Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics',
    url: 'https://arxiv.org/abs/1909.12962',
    note: 'Higher-quality manipulated celebrity videos for cross-dataset generalization.',
  },
  {
    id: '[3]',
    authors: 'Dolhansky et al.',
    title: 'The DeepFake Detection Challenge (DFDC) Dataset',
    url: 'https://arxiv.org/abs/2006.07397',
    note: 'Large-scale dataset diversity and real-world generalization protocols.',
  },
  {
    id: '[4]',
    authors: 'Zi et al.',
    title: 'WildDeepfake: A Challenging Real-World Dataset for Deepfake Detection',
    url: 'https://arxiv.org/abs/2101.01456',
    note: 'Internet-sourced face sequences; keep source-video sequences grouped per split.',
  },
  {
    id: '[5]',
    authors: 'Hernandez-Ortega et al.',
    title: 'DeepFakesON-Phys: DeepFakes Detection based on Heart Rate Estimation',
    url: 'https://arxiv.org/abs/2010.00400',
    note: 'Motivation for learned rPPG physiological features.',
  },
  {
    id: '[6]',
    authors: 'Ciftci, Demir and Yin',
    title: 'FakeCatcher: Detection of Synthetic Portrait Videos using Biological Signals',
    url: 'https://arxiv.org/abs/1901.02212',
    note: 'Spatial and temporal PPG biological signal motivation.',
  },
  {
    id: '[7]',
    authors: 'Hu, Li and Lyu',
    title: 'Exposing GAN-generated Faces Using Inconsistent Corneal Specular Highlights',
    url: 'https://arxiv.org/abs/2009.11924',
    note: 'Motivation for bilateral corneal highlight shape comparison.',
  },
];

export default function GuideTab() {
  return (
    <section id="guide" className="grid">
      <div className="stack">
        <article className="card">
          <small>Evidence boundary &amp; methodology</small>
          <h2>Purpose, streams &amp; calibration</h2>
          <p>
            VeriFace AI is a research dashboard for inspecting spatial, hemodynamic, and ocular
            signals in face video. It is not biometric identity matching, a medical heart-rate
            monitor, or a validated access-control system.
          </p>
          <p>
            <strong>Live capture vs. scripted demos:</strong> Scripted scenarios apply fixed
            weights (<code>0.33 / 0.34 / 0.33</code>, or <code>0.22 / 0.40 / 0.38</code> for{' '}
            <code>c40</code>) to demonstrate fusion. Live camera/video mode runs a pretrained{' '}
            <code>Deep-Fake-Detector-v2</code> Vision Transformer (ONNX INT8) on the tracked face
            crop alongside signal-level spatial forensics, POS/green rPPG cardiac spectra (4s+
            provisional, 8s+ full), and MediaPipe iris corneal highlight IoU.
          </p>
          <p>
            <strong>Missing evidence rule:</strong> A missing pulse, blurred face, blank wall, or
            absent corneal highlight is treated strictly as missing evidence—never as evidence of a
            deepfake.
          </p>
          <hr />
          <h3>Camera calibration protocol</h3>
          <p className="foot">
            To calibrate ocular thresholds for a deployment camera, capture two distinct ~30s
            genuine recordings: fit a candidate lower-tail IoU threshold on recording 1, then verify
            coverage (target ≥70% usable patches, ≥20 samples) and false-flag rate on recording 2.
          </p>
          <h3>Privacy &amp; loopback handling</h3>
          <p className="foot">
            Get informed permission before recording anyone. Live analysis transmits frames only to{' '}
            <code>127.0.0.1:8000</code> in memory without writing images to disk. Resetting or
            leaving the Studio tab stops all camera tracks immediately.
          </p>
        </article>
      </div>

      <div className="stack">
        <article className="card">
          <small>Literature foundation</small>
          <h2>Research references</h2>
          <ul style={{ paddingLeft: 18, margin: '10px 0 0', display: 'grid', gap: 10 }}>
            {REFERENCES.map((ref) => (
              <li key={ref.id} style={{ color: 'var(--mut)', fontSize: 13 }}>
                <strong style={{ color: 'var(--ink)' }}>
                  {ref.id} {ref.authors}
                </strong>{' '}
                <em>{ref.title}</em>{' '}
                <a
                  href={ref.url}
                  target="_blank"
                  rel="noreferrer"
                  style={{ color: 'var(--blue)' }}
                >
                  arXiv
                </a>
                <div className="foot">{ref.note}</div>
              </li>
            ))}
          </ul>
        </article>
      </div>
    </section>
  );
}
