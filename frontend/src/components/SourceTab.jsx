import React from 'react';

export default function SourceTab({ backendHealth, onRefreshHealth }) {
  return (
    <section id="source">
      <article className="card">
        <div className="spread">
          <div>
            <small>Developer workspace</small>
            <h2>Full-Stack Architecture &amp; Local API</h2>
          </div>
          <button onClick={onRefreshHealth}>Check API health</button>
        </div>

        <p>
          This studio pairs a React + Vite frontend with a FastAPI + MediaPipe + OpenCV + SciPy
          forensic backend. Live frames are analyzed in memory and never written to disk.
        </p>

        <pre>{JSON.stringify(backendHealth, null, 2)}</pre>

        <h3>Run locally</h3>
        <pre>{`# Terminal 1 — FastAPI forensic backend
cd backend
.venv\\Scripts\\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite studio
cd frontend
npm run dev`}</pre>
      </article>
    </section>
  );
}
