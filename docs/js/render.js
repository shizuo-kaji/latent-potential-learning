/**
 * High-DPI Canvas renderers for:
 *  - 2D latent potential f(z) heatmap + marching-squares contours + vector field + trajectories
 *  - 3D observation-space embedding D(z) in R^3 (rotatable isometric projection)
 *  - Energy decay chart f(z(t)) synchronized with time cursor t
 */

import {
  computeContourLevels,
  computeDisplayStats,
  embedPoint,
  marchingSquaresSegments,
  samplePotentialGrid,
} from './potentials.js';

export const TRAJ_COLORS = [
  '#1d4e89',
  '#b45309',
  '#0f766e',
  '#9f1239',
  '#4f46e5',
  '#3f6212',
  '#7c2d12',
  '#0369a1',
];

const CSV_COLOR = '#475569';

/**
 * Calm scientific sequential palette (low energy deep slate-blue -> teal -> pale sand high energy).
 */
const PALETTE_STOPS = [
  [0.0, 29, 53, 87],
  [0.24, 42, 92, 128],
  [0.48, 69, 138, 149],
  [0.72, 152, 193, 179],
  [0.9, 228, 224, 200],
  [1.0, 245, 236, 214],
];

function paletteColor(t) {
  const c = Math.max(0, Math.min(1, t));
  for (let i = 0; i < PALETTE_STOPS.length - 1; i++) {
    const s0 = PALETTE_STOPS[i];
    const s1 = PALETTE_STOPS[i + 1];
    if (c >= s0[0] && c <= s1[0]) {
      const f = (c - s0[0]) / (s1[0] - s0[0]);
      return [
        Math.round(s0[1] + (s1[1] - s0[1]) * f),
        Math.round(s0[2] + (s1[2] - s0[2]) * f),
        Math.round(s0[3] + (s1[3] - s0[3]) * f),
      ];
    }
  }
  const last = PALETTE_STOPS[PALETTE_STOPS.length - 1];
  return [last[1], last[2], last[3]];
}

function resizeCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(100, Math.round(rect.width));
  const h = Math.max(100, Math.round(rect.height));
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const bw = Math.round(w * dpr);
  const bh = Math.round(h * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/**
 * 2D Latent Space Renderer.
 */
export class LatentRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.pad = { left: 42, right: 16, top: 14, bottom: 32 };
    this.fieldCache = null;
    this.heatmapCanvas = document.createElement('canvas');
    this.gradTmp = new Float64Array(2);
    this.lastPlotRect = { x: 0, y: 0, w: 1, h: 1 };
  }

  invalidateField() {
    this.fieldCache = null;
  }

  ensureFieldCache(preset, params) {
    if (this.fieldCache) return this.fieldCache;
    const grid = samplePotentialGrid(preset, params, 140, 140);
    const stats = computeDisplayStats(grid, preset.contourMode === 'sqrt' ? 0.9 : 0.97);
    const levels = computeContourLevels(preset, stats, 15);
    const contours = [];
    for (let k = 0; k < levels.length; k++) {
      contours.push(marchingSquaresSegments(grid, levels[k]));
    }

    // Build offscreen heatmap image
    this.heatmapCanvas.width = grid.nx;
    this.heatmapCanvas.height = grid.ny;
    const hctx = this.heatmapCanvas.getContext('2d');
    const img = hctx.createImageData(grid.nx, grid.ny);
    const span = Math.max(1e-6, stats.displayMax - stats.minVal);
    for (let j = 0; j < grid.ny; j++) {
      const destY = grid.ny - 1 - j; // flip so yMax is at top
      const srcRow = j * grid.nx;
      for (let i = 0; i < grid.nx; i++) {
        let t = (grid.values[srcRow + i] - stats.minVal) / span;
        t = Math.max(0, Math.min(1, t));
        if (preset.contourMode === 'sqrt') {
          t = Math.sqrt(t);
        }
        const [r, g, b] = paletteColor(t);
        const idx = (destY * grid.nx + i) * 4;
        img.data[idx] = r;
        img.data[idx + 1] = g;
        img.data[idx + 2] = b;
        img.data[idx + 3] = 255;
      }
    }
    hctx.putImageData(img, 0, 0);

    this.fieldCache = { grid, stats, levels, contours };
    return this.fieldCache;
  }

  clientToWorld(clientX, clientY, preset) {
    const rect = this.canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const p = this.lastPlotRect;
    const u = (px - p.x) / p.w;
    const v = 1 - (py - p.y) / p.h;
    if (u < 0 || u > 1 || v < 0 || v > 1) return null;
    const { xMin, xMax, yMin, yMax } = preset.domain;
    return [xMin + u * (xMax - xMin), yMin + v * (yMax - yMin)];
  }

  render(state) {
    const { preset, params, trajectories, csvTrajectories, simTime, showField, showContours, showCsv, hoverWorld, strings } = state;
    const { ctx, w, h } = resizeCanvas(this.canvas);
    const cache = this.ensureFieldCache(preset, params);

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);

    const plotX = this.pad.left;
    const plotY = this.pad.top;
    const plotW = Math.max(50, w - this.pad.left - this.pad.right);
    const plotH = Math.max(50, h - this.pad.top - this.pad.bottom);
    this.lastPlotRect = { x: plotX, y: plotY, w: plotW, h: plotH };

    const { xMin, xMax, yMin, yMax } = preset.domain;
    const toPxX = (z1) => plotX + ((z1 - xMin) / (xMax - xMin)) * plotW;
    const toPxY = (z2) => plotY + (1 - (z2 - yMin) / (yMax - yMin)) * plotH;

    // 1. Heatmap
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, plotW, plotH);
    ctx.clip();

    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.heatmapCanvas, plotX, plotY, plotW, plotH);

    // 2. Contours (marching squares)
    if (showContours) {
      ctx.lineWidth = 0.85;
      for (let k = 0; k < cache.contours.length; k++) {
        const segs = cache.contours[k];
        ctx.strokeStyle = k < 5 ? 'rgba(255,255,255,0.42)' : 'rgba(15,23,42,0.22)';
        ctx.beginPath();
        for (let i = 0; i < segs.length; i += 4) {
          ctx.moveTo(plotX + segs[i] * plotW, plotY + (1 - segs[i + 1]) * plotH);
          ctx.lineTo(plotX + segs[i + 2] * plotW, plotY + (1 - segs[i + 3]) * plotH);
        }
        ctx.stroke();
      }
    }

    // 3. Normalized negative gradient vector field
    if (showField) {
      const gxCount = 17;
      const gyCount = 17;
      const cellW = plotW / gxCount;
      const cellH = plotH / gyCount;
      const arrowLen = Math.min(cellW, cellH) * 0.36;
      const g = this.gradTmp;

      // Collect norms for gentle log scaling of opacity
      let maxLog = 1e-6;
      const samples = new Float64Array(gxCount * gyCount * 3);
      for (let j = 0; j < gyCount; j++) {
        const z2 = yMin + ((j + 0.5) / gyCount) * (yMax - yMin);
        for (let i = 0; i < gxCount; i++) {
          const z1 = xMin + ((i + 0.5) / gxCount) * (xMax - xMin);
          preset.grad(z1, z2, params, g);
          const norm = Math.hypot(g[0], g[1]);
          const lm = Math.log1p(norm);
          if (lm > maxLog) maxLog = lm;
          const idx = (j * gxCount + i) * 3;
          samples[idx] = -g[0];
          samples[idx + 1] = -g[1];
          samples[idx + 2] = norm;
        }
      }

      ctx.lineWidth = 1.05;
      for (let j = 0; j < gyCount; j++) {
        const z2 = yMin + ((j + 0.5) / gyCount) * (yMax - yMin);
        const cy = toPxY(z2);
        for (let i = 0; i < gxCount; i++) {
          const z1 = xMin + ((i + 0.5) / gxCount) * (xMax - xMin);
          const cx = toPxX(z1);
          const idx = (j * gxCount + i) * 3;
          const norm = samples[idx + 2];
          if (norm < 1e-5) continue;
          const ux = samples[idx] / norm;
          const uy = -samples[idx + 1] / norm; // screen y inverted
          const alpha = 0.22 + 0.52 * (Math.log1p(norm) / maxLog);

          const x0 = cx - ux * arrowLen * 0.45;
          const y0 = cy - uy * arrowLen * 0.45;
          const x1 = cx + ux * arrowLen * 0.55;
          const y1 = cy + uy * arrowLen * 0.55;

          ctx.strokeStyle = `rgba(15, 23, 42, ${alpha.toFixed(3)})`;
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          // arrowhead
          const head = 3.6;
          ctx.lineTo(x1 - head * (ux * 0.8 + uy * 0.55), y1 - head * (uy * 0.8 - ux * 0.55));
          ctx.moveTo(x1, y1);
          ctx.lineTo(x1 - head * (ux * 0.8 - uy * 0.55), y1 - head * (uy * 0.8 + ux * 0.55));
          ctx.stroke();
        }
      }
    }

    // 4. Imported CSV overlay trajectories (dashed)
    if (showCsv && csvTrajectories.length > 0) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.9;
      ctx.strokeStyle = CSV_COLOR;
      for (const tr of csvTrajectories) {
        if (tr.count < 2) continue;
        ctx.beginPath();
        ctx.moveTo(toPxX(tr.z[0]), toPxY(tr.z[1]));
        for (let i = 1; i < tr.count; i++) {
          ctx.lineTo(toPxX(tr.z[2 * i]), toPxY(tr.z[2 * i + 1]));
        }
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#ffffff';
        ctx.strokeStyle = CSV_COLOR;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(toPxX(tr.z[0]), toPxY(tr.z[1]), 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.9;
      }
      ctx.restore();
    }

    // 5. Integrated RK4 trajectories
    for (let k = 0; k < trajectories.length; k++) {
      const tr = trajectories[k];
      const color = TRAJ_COLORS[k % TRAJ_COLORS.length];
      if (tr.count === 0) continue;

      // Full faint path preview so users see asymptotic basin immediately
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.28;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(toPxX(tr.z[0]), toPxY(tr.z[1]));
      for (let i = 1; i < tr.count; i++) {
        ctx.lineTo(toPxX(tr.z[2 * i]), toPxY(tr.z[2 * i + 1]));
      }
      ctx.stroke();

      // Active path up to simTime
      let lastIdx = 0;
      for (let i = 0; i < tr.count; i++) {
        if (tr.t[i] <= simTime) lastIdx = i;
        else break;
      }

      ctx.globalAlpha = 0.96;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(toPxX(tr.z[0]), toPxY(tr.z[1]));
      for (let i = 1; i <= lastIdx; i++) {
        ctx.lineTo(toPxX(tr.z[2 * i]), toPxY(tr.z[2 * i + 1]));
      }
      ctx.stroke();

      // Seed marker
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(toPxX(tr.z[0]), toPxY(tr.z[1]), 4.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Current position marker
      ctx.fillStyle = color;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(toPxX(tr.z[2 * lastIdx]), toPxY(tr.z[2 * lastIdx + 1]), 5.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    // 6. Pointer hover crosshair
    if (hoverWorld) {
      const hx = toPxX(hoverWorld[0]);
      const hy = toPxY(hoverWorld[1]);
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.55)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx - 8, hy);
      ctx.lineTo(hx + 8, hy);
      ctx.moveTo(hx, hy - 8);
      ctx.lineTo(hx, hy + 8);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(hx, hy, 4, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.restore();

    // Plot border & ticks
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 1;
    ctx.strokeRect(plotX, plotY, plotW, plotH);

    ctx.fillStyle = '#475569';
    ctx.font = '11px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const xTicks = 5;
    for (let i = 0; i < xTicks; i++) {
      const f = i / (xTicks - 1);
      const val = xMin + f * (xMax - xMin);
      const px = plotX + f * plotW;
      ctx.beginPath();
      ctx.moveTo(px, plotY + plotH);
      ctx.lineTo(px, plotY + plotH + 4);
      ctx.stroke();
      ctx.fillText(val.toFixed(1), px, plotY + plotH + 6);
    }

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const yTicks = 5;
    for (let i = 0; i < yTicks; i++) {
      const f = i / (yTicks - 1);
      const val = yMin + f * (yMax - yMin);
      const py = plotY + (1 - f) * plotH;
      ctx.beginPath();
      ctx.moveTo(plotX - 4, py);
      ctx.lineTo(plotX, py);
      ctx.stroke();
      ctx.fillText(val.toFixed(1), plotX - 7, py);
    }

    // Axis labels
    ctx.fillStyle = '#1e293b';
    ctx.font = 'italic 12px Georgia, serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillText(strings.axisZ1, plotX + plotW, h - 2);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(strings.axisZ2, 6, plotY);

    return cache.stats;
  }
}

/**
 * 3D Observation Space Renderer D(z) in R^3.
 */
export class ObservedRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.yaw = -0.68;
    this.pitch = 0.56;
    this.pTmp = new Float64Array(3);
  }

  rotateBy(dx, dy) {
    this.yaw += dx * 0.008;
    this.pitch = Math.max(-1.2, Math.min(1.25, this.pitch + dy * 0.008));
  }

  resetView() {
    this.yaw = -0.68;
    this.pitch = 0.56;
  }

  project(x, y, z, cx, cy, scale) {
    const cyaw = Math.cos(this.yaw);
    const syaw = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);

    // Rotate around z (yaw), then x (pitch)
    const rx = cyaw * x - syaw * y;
    const ry = syaw * x + cyaw * y;
    const rz = z;

    const py = cp * ry - sp * rz;
    const pz = sp * ry + cp * rz;
    const persp = 5.4 / (5.4 + py * 0.45);
    return [cx + rx * scale * persp, cy - pz * scale * persp, py];
  }

  render(state) {
    const { preset, params, trajectories, csvTrajectories, simTime, embedMode, gridStats, showCsv } = state;
    const { ctx, w, h } = resizeCanvas(this.canvas);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);

    if (!gridStats) return;

    const cx = w * 0.5;
    const cy = h * 0.52;
    const scale = Math.min(w, h) * 0.205;
    const { xMin, xMax, yMin, yMax } = preset.domain;
    const p = this.pTmp;

    // Surface wireframe mesh
    const M = 15;
    ctx.lineWidth = 0.8;
    ctx.strokeStyle = 'rgba(100, 116, 139, 0.34)';

    for (let j = 0; j < M; j++) {
      const z2 = yMin + (j / (M - 1)) * (yMax - yMin);
      ctx.beginPath();
      for (let i = 0; i < M; i++) {
        const z1 = xMin + (i / (M - 1)) * (xMax - xMin);
        embedPoint(preset, z1, z2, params, embedMode, gridStats, p);
        const [sx, sy] = this.project(p[0], p[1], p[2], cx, cy, scale);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
    }

    for (let i = 0; i < M; i++) {
      const z1 = xMin + (i / (M - 1)) * (xMax - xMin);
      ctx.beginPath();
      for (let j = 0; j < M; j++) {
        const z2 = yMin + (j / (M - 1)) * (yMax - yMin);
        embedPoint(preset, z1, z2, params, embedMode, gridStats, p);
        const [sx, sy] = this.project(p[0], p[1], p[2], cx, cy, scale);
        if (j === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
    }

    // Subtle axes triad
    const origin = this.project(-1.55, -1.55, -0.95, cx, cy, scale);
    const axes = [
      { pt: this.project(-0.95, -1.55, -0.95, cx, cy, scale), label: 'x₁' },
      { pt: this.project(-1.55, -0.95, -0.95, cx, cy, scale), label: 'x₂' },
      { pt: this.project(-1.55, -1.55, -0.35, cx, cy, scale), label: 'x₃' },
    ];
    ctx.strokeStyle = '#64748b';
    ctx.lineWidth = 1.1;
    ctx.fillStyle = '#475569';
    ctx.font = 'italic 11px Georgia, serif';
    for (const ax of axes) {
      ctx.beginPath();
      ctx.moveTo(origin[0], origin[1]);
      ctx.lineTo(ax.pt[0], ax.pt[1]);
      ctx.stroke();
      ctx.fillText(ax.label, ax.pt[0] + 4, ax.pt[1] + 3);
    }

    // CSV overlay trajectories in observation space
    if (showCsv && csvTrajectories.length > 0) {
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = CSV_COLOR;
      ctx.lineWidth = 1.6;
      for (const tr of csvTrajectories) {
        if (tr.count < 2) continue;
        ctx.beginPath();
        for (let i = 0; i < tr.count; i++) {
          embedPoint(preset, tr.z[2 * i], tr.z[2 * i + 1], params, embedMode, gridStats, p);
          const [sx, sy] = this.project(p[0], p[1], p[2], cx, cy, scale);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    // Synchronized RK4 trajectories D(z(t))
    for (let k = 0; k < trajectories.length; k++) {
      const tr = trajectories[k];
      const color = TRAJ_COLORS[k % TRAJ_COLORS.length];
      if (tr.count === 0) continue;

      let lastIdx = 0;
      for (let i = 0; i < tr.count; i++) {
        if (tr.t[i] <= simTime) lastIdx = i;
        else break;
      }

      // Faint preview
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.24;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      for (let i = 0; i < tr.count; i++) {
        embedPoint(preset, tr.z[2 * i], tr.z[2 * i + 1], params, embedMode, gridStats, p);
        const [sx, sy] = this.project(p[0], p[1], p[2], cx, cy, scale);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();

      // Active curve
      ctx.globalAlpha = 0.96;
      ctx.lineWidth = 2.3;
      ctx.beginPath();
      for (let i = 0; i <= lastIdx; i++) {
        embedPoint(preset, tr.z[2 * i], tr.z[2 * i + 1], params, embedMode, gridStats, p);
        const [sx, sy] = this.project(p[0], p[1], p[2], cx, cy, scale);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();

      // Active head dot
      embedPoint(preset, tr.z[2 * lastIdx], tr.z[2 * lastIdx + 1], params, embedMode, gridStats, p);
      const [hx, hy] = this.project(p[0], p[1], p[2], cx, cy, scale);
      ctx.fillStyle = color;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(hx, hy, 4.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }
}

/**
 * Energy Decay Chart Renderer f(z(t)).
 */
export class EnergyRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.pad = { left: 54, right: 16, top: 26, bottom: 28 };
  }

  render(state) {
    const { preset, params, trajectories, csvTrajectories, simTime, showCsv, strings } = state;
    const { ctx, w, h } = resizeCanvas(this.canvas);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);

    const plotX = this.pad.left;
    const plotY = this.pad.top;
    const plotW = Math.max(60, w - this.pad.left - this.pad.right);
    const plotH = Math.max(40, h - this.pad.top - this.pad.bottom);

    // Gather energy & time bounds
    let tMax = Math.max(0.5, params.tMax);
    let fMin = Infinity;
    let fMax = -Infinity;

    for (const tr of trajectories) {
      if (tr.count === 0) continue;
      if (tr.t[tr.count - 1] > tMax) tMax = tr.t[tr.count - 1];
      for (let i = 0; i < tr.count; i++) {
        const v = tr.f[i];
        if (v < fMin) fMin = v;
        if (v > fMax) fMax = v;
      }
    }

    const csvEnergies = [];
    if (showCsv && csvTrajectories.length > 0) {
      for (const tr of csvTrajectories) {
        const arr = new Float64Array(tr.count);
        if (tr.count > 0 && tr.t[tr.count - 1] > tMax) tMax = tr.t[tr.count - 1];
        for (let i = 0; i < tr.count; i++) {
          const v = preset.value(tr.z[2 * i], tr.z[2 * i + 1], params);
          arr[i] = v;
          if (Number.isFinite(v)) {
            if (v < fMin) fMin = v;
            if (v > fMax) fMax = v;
          }
        }
        csvEnergies.push(arr);
      }
    }

    if (!Number.isFinite(fMin) || !Number.isFinite(fMax)) {
      fMin = -1;
      fMax = 1;
    }
    const span = Math.max(1e-4, fMax - fMin);
    fMin -= span * 0.08;
    fMax += span * 0.08;

    const toX = (t) => plotX + (t / tMax) * plotW;
    const toY = (f) => plotY + (1 - (f - fMin) / (fMax - fMin)) * plotH;

    // Gridlines
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 0.9;
    ctx.fillStyle = '#475569';
    ctx.font = '10.5px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    const yTicks = 4;
    for (let i = 0; i < yTicks; i++) {
      const frac = i / (yTicks - 1);
      const val = fMin + frac * (fMax - fMin);
      const py = plotY + (1 - frac) * plotH;
      ctx.beginPath();
      ctx.moveTo(plotX, py);
      ctx.lineTo(plotX + plotW, py);
      ctx.stroke();
      const label = Math.abs(val) >= 100 || (Math.abs(val) < 0.01 && Math.abs(val) > 0)
        ? val.toExponential(1)
        : val.toFixed(2);
      ctx.fillText(label, plotX - 6, py);
    }

    // Current time cursor
    const cursorX = toX(Math.min(simTime, tMax));
    ctx.strokeStyle = 'rgba(15, 118, 110, 0.35)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(cursorX, plotY);
    ctx.lineTo(cursorX, plotY + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    // CSV dashed curves
    if (showCsv && csvTrajectories.length > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = CSV_COLOR;
      ctx.lineWidth = 1.5;
      for (let k = 0; k < csvTrajectories.length; k++) {
        const tr = csvTrajectories[k];
        const en = csvEnergies[k];
        if (tr.count < 2) continue;
        ctx.beginPath();
        ctx.moveTo(toX(tr.t[0]), toY(en[0]));
        for (let i = 1; i < tr.count; i++) {
          ctx.lineTo(toX(tr.t[i]), toY(en[i]));
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    // RK4 energy curves
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, plotW, plotH);
    ctx.clip();
    for (let k = 0; k < trajectories.length; k++) {
      const tr = trajectories[k];
      const color = TRAJ_COLORS[k % TRAJ_COLORS.length];
      if (tr.count === 0) continue;

      // Full faint line
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.25;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(toX(tr.t[0]), toY(tr.f[0]));
      for (let i = 1; i < tr.count; i++) {
        ctx.lineTo(toX(tr.t[i]), toY(tr.f[i]));
      }
      ctx.stroke();

      // Active line up to simTime
      let lastIdx = 0;
      for (let i = 0; i < tr.count; i++) {
        if (tr.t[i] <= simTime) lastIdx = i;
        else break;
      }
      ctx.globalAlpha = 0.96;
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      ctx.moveTo(toX(tr.t[0]), toY(tr.f[0]));
      for (let i = 1; i <= lastIdx; i++) {
        ctx.lineTo(toX(tr.t[i]), toY(tr.f[i]));
      }
      ctx.stroke();

      // Marker
      ctx.fillStyle = color;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.arc(toX(tr.t[lastIdx]), toY(tr.f[lastIdx]), 4.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    ctx.restore();

    // Axes border
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 1;
    ctx.strokeRect(plotX, plotY, plotW, plotH);

    // X ticks
    ctx.fillStyle = '#475569';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const xTicks = 5;
    for (let i = 0; i < xTicks; i++) {
      const frac = i / (xTicks - 1);
      const val = frac * tMax;
      const px = plotX + frac * plotW;
      ctx.fillText(val.toFixed(1), px, plotY + plotH + 5);
    }

    // Axis labels
    ctx.fillStyle = '#1e293b';
    ctx.font = 'italic 11.5px Georgia, serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillText(strings.axisTime, plotX + plotW, h - 1);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(strings.axisEnergy, plotX, 6);
  }
}
