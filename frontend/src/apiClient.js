const SPACE_BASE = 'https://stopcheese-veriface-ai-studio.hf.space';

export const IS_LOCAL =
  typeof window !== 'undefined' &&
  ['127.0.0.1', 'localhost'].includes(window.location.hostname);

async function callGradioEndpoint(name, payload, timeoutMs = 25000) {
  const postResp = await fetch(`${SPACE_BASE}/gradio_api/call/${name}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ data: [JSON.stringify(payload)] }),
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!postResp.ok) {
    throw new Error(`Cloud AI returned ${postResp.status}`);
  }
  const { event_id } = await postResp.json();
  if (!event_id) {
    throw new Error('Missing Gradio event_id');
  }

  const sseResp = await fetch(`${SPACE_BASE}/gradio_api/call/${name}/${event_id}`, {
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!sseResp.ok) {
    throw new Error(`Cloud AI stream returned ${sseResp.status}`);
  }
  const text = await sseResp.text();
  const lines = text.split(/\r?\n/);
  let currentEvent = '';
  for (const line of lines) {
    if (line.startsWith('event:')) {
      currentEvent = line.slice(6).trim();
    } else if (line.startsWith('data:') && currentEvent === 'complete') {
      const parsed = JSON.parse(line.slice(5).trim());
      return Array.isArray(parsed) ? parsed[0] : parsed;
    } else if (line.startsWith('data:') && currentEvent === 'error') {
      throw new Error(`Cloud AI error: ${line.slice(5).trim()}`);
    }
  }
  throw new Error('Incomplete response from Cloud AI');
}

export async function fetchHealth() {
  if (IS_LOCAL) {
    const resp = await fetch('/api/health', { signal: AbortSignal.timeout(2500) });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return await resp.json();
  }

  // Trigger wake-up if sleeping and check Gradio API readiness
  const resp = await fetch(`${SPACE_BASE}/gradio_api/info`, {
    cache: 'no-store',
    signal: AbortSignal.timeout(8000),
  });
  if (!resp.ok) {
    return {
      status: 'waking',
      trained_weights: true,
      note: 'Waking Hugging Face ZeroGPU engine (~1–2 min)...',
    };
  }
  const info = await resp.json();
  const hasApi = Boolean(info?.named_endpoints?.['/analyze_api']);
  return {
    status: hasApi ? 'ok' : 'waking',
    mode: 'cloud-hf-zerogpu',
    trained_weights: true,
    ai_model: 'Dual-ViT FP32 Ensemble (Hugging Face ZeroGPU)',
    space_url: SPACE_BASE,
    channels: ['spatial-vit-ensemble', 'hemodynamics', 'ocular', 'fusion'],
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
  return await callGradioEndpoint('analyze_api', payload, 25000);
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
  return await callGradioEndpoint('batch_api', payload, 45000);
}
