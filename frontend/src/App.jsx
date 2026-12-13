import React, { useCallback, useEffect, useState } from 'react';
import { fetchHealth } from './apiClient';
import StudioTab from './components/StudioTab';
import BenchmarksTab from './components/BenchmarksTab';
import GuideTab from './components/GuideTab';
import SourceTab from './components/SourceTab';

export default function App() {
  const [tab, setTab] = useState('studio');
  const [status, setStatus] = useState('Local workspace · No capture active');
  const [backendHealth, setBackendHealth] = useState({ status: 'checking' });
  const [lastLatencyMs, setLastLatencyMs] = useState(null);

  const checkHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setBackendHealth(data);
    } catch (err) {
      setBackendHealth({ status: 'offline', error: err.message });
    }
  }, []);

  useEffect(() => {
    checkHealth();
    const timer = setInterval(checkHealth, 6000);
    return () => clearInterval(timer);
  }, [checkHealth]);

  const backendOnline = backendHealth?.status === 'ok';
  const backendWaking = backendHealth?.status === 'waking';

  return (
    <main id="app">
      <header>
        <div className="brand">
          <span className="mark">Vf</span>VeriFace AI
        </div>
        <span className={`tag ${backendOnline ? '' : backendWaking ? 'warn' : 'err'}`}>
          {backendOnline
            ? backendHealth?.mode === 'browser-ai'
              ? backendHealth?.trained_weights
                ? 'AI + BROWSER ENGINE READY'
                : 'TRACKING READY · LOADING AI…'
              : backendHealth?.trained_weights
                ? 'AI + API CONNECTED'
                : 'API CONNECTED'
            : backendWaking
              ? 'LOADING BROWSER AI…'
              : 'API OFFLINE'}
        </span>
      </header>

      <div className="intro">
        <span className="eyebrow">Forensic workspace / 01</span>
        <h1>Verification studio</h1>
        <p>
          Inspect the image, the pulse signal and the eyes. See which observations support a
          decision and which are missing.
        </p>
      </div>

      <nav aria-label="Workspace">
        <button aria-selected={tab === 'studio'} onClick={() => setTab('studio')}>
          Studio
        </button>
        <button aria-selected={tab === 'bench'} onClick={() => setTab('bench')}>
          Benchmarks
        </button>
        <button aria-selected={tab === 'guide'} onClick={() => setTab('guide')}>
          Guide &amp; references
        </button>
        <button aria-selected={tab === 'source'} onClick={() => setTab('source')}>
          Source &amp; API
        </button>
      </nav>

      {tab === 'studio' && (
        <StudioTab
          backendOnline={backendOnline}
          onStatusChange={setStatus}
          onLatencySample={setLastLatencyMs}
        />
      )}
      {tab === 'bench' && <BenchmarksTab lastLatencyMs={lastLatencyMs} />}
      {tab === 'guide' && <GuideTab />}
      {tab === 'source' && (
        <SourceTab backendHealth={backendHealth} onRefreshHealth={checkHealth} />
      )}

      <footer className="foot" aria-live="polite">
        {status}
      </footer>
    </main>
  );
}
