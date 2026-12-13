import React, { useEffect, useRef } from 'react';

export function HeatmapPlot({ grid }) {
  const ref = useRef(null);

  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    ctx.clearRect(0, 0, c.width, c.height);
    if (!grid || grid.length === 0) return;

    const cols = 40;
    const rows = 6;
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const val = grid[j * cols + i] ?? 0;
        const alpha = 0.08 + val * 0.88;
        ctx.fillStyle = `rgba(131, 207, 255, ${alpha.toFixed(3)})`;
        ctx.fillRect(i * 10, j * 11, 9, 10);
      }
    }
  }, [grid]);

  return <canvas ref={ref} className="plot" width={400} height={66} />;
}

export function WaveformPlot({ samples }) {
  const ref = useRef(null);

  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    ctx.clearRect(0, 0, c.width, c.height);
    if (!samples || samples.length < 2) return;

    const lo = Math.min(...samples);
    const hi = Math.max(...samples);
    const span = hi - lo || 1;
    ctx.strokeStyle = '#77edbe';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    samples.forEach((n, i) => {
      const x = (i * c.width) / (samples.length - 1);
      const y = 58 - (50 * (n - lo)) / span;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }, [samples]);

  return <canvas ref={ref} className="plot" width={400} height={66} />;
}

export function SyntheticSceneCanvas({ active }) {
  const ref = useRef(null);

  useEffect(() => {
    const cv = ref.current;
    if (!cv || !active) return;
    const g = cv.getContext('2d');
    const w = cv.width;
    const h = cv.height;

    g.clearRect(0, 0, w, h);
    g.fillStyle = '#0b171f';
    g.fillRect(0, 0, w, h);
    g.strokeStyle = '#1b2c35';
    g.lineWidth = 1;
    for (let i = 0; i < w; i += 32) {
      g.beginPath();
      g.moveTo(i, 0);
      g.lineTo(i, h);
      g.stroke();
    }
    for (let i = 0; i < h; i += 32) {
      g.beginPath();
      g.moveTo(0, i);
      g.lineTo(w, i);
      g.stroke();
    }

    g.save();
    g.translate(320, 194);
    g.strokeStyle = '#56847d';
    for (let i = -4; i <= 4; i++) {
      g.beginPath();
      g.ellipse(0, 0, Math.max(2, Math.abs(i) * 21), 128, 0, 0, Math.PI * 2);
      g.stroke();
    }
    for (let i = -3; i <= 3; i++) {
      g.beginPath();
      g.ellipse(0, i * 31, 84 * Math.sqrt(1 - ((i * 31) / 128) ** 2), 8, 0, 0, Math.PI * 2);
      g.stroke();
    }
    g.restore();

    g.strokeStyle = '#77edbe';
    g.strokeRect(218, 49, 204, 284);
    g.font = '12px ui-monospace, monospace';
    for (const [x, y, bw, bh, name] of [
      [286, 102, 68, 26, 'F'],
      [243, 204, 40, 27, 'L'],
      [357, 204, 40, 27, 'R'],
    ]) {
      g.fillStyle = '#77edbe33';
      g.fillRect(x, y, bw, bh);
      g.strokeRect(x, y, bw, bh);
      g.fillStyle = '#a9eacb';
      g.fillText(name, x + 4, y + 16);
    }

    for (const x of [282, 358]) {
      g.strokeStyle = '#ffc678';
      g.beginPath();
      g.arc(x, 167, 7, 0, Math.PI * 2);
      g.moveTo(x, 167);
      g.lineTo(x + 19, 156);
      g.stroke();
    }

    g.fillStyle = '#a4bbb7';
    g.fillText('SYNTHETIC SUBJECT   /   ROI MAP', 18, 377);
  }, [active]);

  return <canvas ref={ref} width={640} height={400} aria-label="Synthetic face diagram and sampling regions" />;
}

export function LiveOverlayCanvas({ rois, ocularOverlays, videoDims }) {
  const ref = useRef(null);

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const g = cv.getContext('2d');
    const cw = cv.width;
    const ch = cv.height;
    g.clearRect(0, 0, cw, ch);

    // Map normalized [0,1] video coordinates onto letterboxed object-fit:contain area
    const vw = videoDims?.width || cw;
    const vh = videoDims?.height || ch;
    const scale = Math.min(cw / vw, ch / vh);
    const dw = vw * scale;
    const dh = vh * scale;
    const ox = (cw - dw) / 2;
    const oy = (ch - dh) / 2;

    const toPx = (nx, ny) => [ox + nx * dw, oy + ny * dh];

    if (rois?.face_bbox) {
      const [x, y, w, h] = rois.face_bbox;
      const [px, py] = toPx(x, y);
      g.strokeStyle = '#77edbe';
      g.lineWidth = 1.5;
      g.strokeRect(px, py, w * dw, h * dh);

      g.font = '11px ui-monospace, monospace';
      for (const [key, label] of [
        ['forehead', 'F'],
        ['left_cheek', 'L'],
        ['right_cheek', 'R'],
      ]) {
        const box = rois[key];
        if (!box) continue;
        const [rx, ry] = toPx(box[0], box[1]);
        const rw = box[2] * dw;
        const rh = box[3] * dh;
        g.fillStyle = 'rgba(119, 237, 190, 0.22)';
        g.fillRect(rx, ry, rw, rh);
        g.strokeStyle = '#77edbe';
        g.strokeRect(rx, ry, rw, rh);
        g.fillStyle = '#eff8f7';
        g.fillText(label, rx + 3, ry + 12);
      }
    } else {
      // Fallback fixed sampling guide boxes
      g.strokeStyle = 'rgba(162, 180, 189, 0.45)';
      g.setLineDash([4, 4]);
      g.font = '11px ui-monospace, monospace';
      for (const [nx, ny, nw, nh, lbl] of [
        [0.45, 0.25, 0.09, 0.08, 'F'],
        [0.36, 0.52, 0.08, 0.08, 'L'],
        [0.56, 0.52, 0.08, 0.08, 'R'],
      ]) {
        const [rx, ry] = toPx(nx, ny);
        g.strokeRect(rx, ry, nw * dw, nh * dh);
        g.fillStyle = 'rgba(162, 180, 189, 0.7)';
        g.fillText(lbl, rx + 3, ry + 12);
      }
      g.setLineDash([]);
    }

    if (ocularOverlays) {
      g.strokeStyle = '#ffc678';
      g.lineWidth = 1.6;
      for (const [irisKey, offKey] of [
        ['left_iris', 'left_highlight_offset'],
        ['right_iris', 'right_highlight_offset'],
      ]) {
        const iris = ocularOverlays[irisKey];
        if (!iris) continue;
        const [ix, iy] = toPx(iris[0], iris[1]);
        g.beginPath();
        g.arc(ix, iy, 6, 0, Math.PI * 2);
        const off = ocularOverlays[offKey];
        if (off) {
          g.moveTo(ix, iy);
          g.lineTo(ix + off[0] * dw * 3.5, iy + off[1] * dh * 3.5);
        }
        g.stroke();
      }
    }
  }, [rois, ocularOverlays, videoDims]);

  return <canvas ref={ref} className="overlay" width={640} height={400} aria-label="Live tracking ROI overlay" />;
}
