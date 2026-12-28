/**
 * Mathematical core for latent potential gradient flow:
 *   dz/dt = -s * grad f(z)
 *
 * Pure ES2022 module (no DOM dependencies). Uses Float64Array buffers for
 * potential grids and integrated trajectories.
 */

export const DEFAULT_PARAMS = {
  barrier: 1.0,
  tiltX: 0.0,
  tiltY: 0.0,
  aniso: 1.0,
  timeScale: 1.0,
  dt: 0.02,
  substeps: 6,
  noise: 0.0,
  tMax: 6.0,
};

/**
 * Preset definitions.
 * Systems marked repoSystem mirror docs/SYSTEMS.md and
 * src/approx_gradfield/data/generate.py.
 */
export const PRESETS = {
  double_well: {
    id: 'double_well',
    repoSystem: 'double_well',
    sourceTag: 'repo',
    domain: { xMin: -2.6, xMax: 2.6, yMin: -2.4, yMax: 2.4 },
    escapePad: 1.6,
    gradClip: null,
    defaults: { barrier: 1.0, tiltX: 0.0, tiltY: 0.0, aniso: 1.0, timeScale: 1.0, dt: 0.03, substeps: 6, tMax: 6.0 },
    formulaTex: 'f(z) = b\\!\\left(\\tfrac{z_1^4}{4} - \\tfrac{z_1^2}{2}\\right) + \\tfrac{1.1\\,\\alpha}{2} z_2^2 - c_1 z_1 - c_2 z_2',
    formulaText: 'f(z) = b(z₁⁴/4 − z₁²/2) + (1.1α/2)z₂² − c₁z₁ − c₂z₂',
    seeds: [
      [-1.95, 1.55],
      [-0.35, 1.85],
      [0.35, 1.85],
      [1.95, 1.55],
      [-0.22, -1.75],
      [0.22, -1.75],
    ],
    contourMode: 'linear',
    value(z1, z2, p) {
      const b = p.barrier;
      const a = 1.1 * p.aniso;
      return b * (0.25 * z1 * z1 * z1 * z1 - 0.5 * z1 * z1) + 0.5 * a * z2 * z2 - p.tiltX * z1 - p.tiltY * z2;
    },
    grad(z1, z2, p, out) {
      const b = p.barrier;
      const a = 1.1 * p.aniso;
      out[0] = b * (z1 * z1 * z1 - z1) - p.tiltX;
      out[1] = a * z2 - p.tiltY;
      return out;
    },
  },

  himmelblau: {
    id: 'himmelblau',
    repoSystem: 'himmelblau_grad',
    sourceTag: 'repo',
    domain: { xMin: -5.2, xMax: 5.2, yMin: -5.2, yMax: 5.2 },
    escapePad: 1.8,
    gradClip: 50.0, // matches gmax = 50.0 in generate.py (positive scaling preserves descent)
    defaults: { barrier: 1.0, tiltX: 0.0, tiltY: 0.0, aniso: 1.0, timeScale: 1.0, dt: 0.015, substeps: 8, tMax: 1.8 },
    formulaTex: 'f(z) = b\\!\\left[(z_1^2 + z_2 - 11)^2 + \\alpha (z_1 + z_2^2 - 7)^2\\right] - 12(c_1 z_1 + c_2 z_2)',
    formulaText: 'f(z) = b[(z₁² + z₂ − 11)² + α(z₁ + z₂² − 7)²] − 12(c₁z₁ + c₂z₂)',
    seeds: [
      [-0.35, -0.7],
      [0.15, -1.2],
      [-0.9, -0.5],
      [0.5, 0.2],
      [-1.4, 1.5],
      [1.8, -1.6],
    ],
    contourMode: 'sqrt',
    value(z1, z2, p) {
      const u = z1 * z1 + z2 - 11.0;
      const v = z1 + z2 * z2 - 7.0;
      return p.barrier * (u * u + p.aniso * v * v) - 12.0 * (p.tiltX * z1 + p.tiltY * z2);
    },
    grad(z1, z2, p, out) {
      const u = z1 * z1 + z2 - 11.0;
      const v = z1 + z2 * z2 - 7.0;
      out[0] = p.barrier * (4.0 * z1 * u + 2.0 * p.aniso * v) - 12.0 * p.tiltX;
      out[1] = p.barrier * (2.0 * u + 4.0 * p.aniso * z2 * v) - 12.0 * p.tiltY;
      return out;
    },
  },

  quadratic: {
    id: 'quadratic',
    repoSystem: 'quadratic_grad',
    sourceTag: 'repo',
    domain: { xMin: -2.8, xMax: 2.8, yMin: -2.8, yMax: 2.8 },
    escapePad: 2.0,
    gradClip: null,
    defaults: { barrier: 1.0, tiltX: 0.0, tiltY: 0.0, aniso: 1.0, timeScale: 1.0, dt: 0.03, substeps: 6, tMax: 5.0 },
    formulaTex: 'f(z) = \\tfrac{b}{2}\\!\\left(z_1^2 + 1.5\\,\\alpha z_2^2\\right) - c_1 z_1 - c_2 z_2',
    formulaText: 'f(z) = (b/2)(z₁² + 1.5α z₂²) − c₁z₁ − c₂z₂',
    seeds: [
      [-2.2, 2.0],
      [2.2, 2.0],
      [-2.2, -2.0],
      [2.2, -2.0],
      [0.0, 2.3],
      [2.4, 0.0],
    ],
    contourMode: 'linear',
    value(z1, z2, p) {
      return 0.5 * p.barrier * (z1 * z1 + 1.5 * p.aniso * z2 * z2) - p.tiltX * z1 - p.tiltY * z2;
    },
    grad(z1, z2, p, out) {
      out[0] = p.barrier * z1 - p.tiltX;
      out[1] = 1.5 * p.barrier * p.aniso * z2 - p.tiltY;
      return out;
    },
  },

  radial_ring: {
    id: 'radial_ring',
    repoSystem: null,
    sourceTag: 'synthetic',
    domain: { xMin: -2.8, xMax: 2.8, yMin: -2.8, yMax: 2.8 },
    escapePad: 1.6,
    gradClip: null,
    defaults: { barrier: 1.0, tiltX: 0.0, tiltY: 0.0, aniso: 1.0, timeScale: 1.0, dt: 0.03, substeps: 6, tMax: 5.0 },
    formulaTex: 'f(z) = \\tfrac{b}{4R^2}(r^2 - R^2)^2 + \\tfrac{\\alpha - 1}{2} z_2^2 - c_1 z_1 - c_2 z_2',
    formulaText: 'f(z) = b(r² − R²)²/(4R²) + ((α − 1)/2)z₂² − c₁z₁ − c₂z₂',
    constantsNote: 'r² = z₁² + z₂², R = 1.5',
    seeds: [
      [0.24, 0.14],
      [-0.22, 0.16],
      [-0.18, -0.22],
      [0.18, -0.22],
      [2.35, 1.35],
      [-2.25, -1.3],
    ],
    contourMode: 'linear',
    value(z1, z2, p) {
      const R2 = 1.5 * 1.5;
      const r2 = z1 * z1 + z2 * z2;
      const diff = r2 - R2;
      return p.barrier * (diff * diff) / (4.0 * R2) + 0.5 * (p.aniso - 1.0) * z2 * z2 - p.tiltX * z1 - p.tiltY * z2;
    },
    grad(z1, z2, p, out) {
      const R2 = 1.5 * 1.5;
      const r2 = z1 * z1 + z2 * z2;
      const u = p.barrier * (r2 - R2) / R2;
      out[0] = u * z1 - p.tiltX;
      out[1] = (u + (p.aniso - 1.0)) * z2 - p.tiltY;
      return out;
    },
  },

  saddle: {
    id: 'saddle',
    repoSystem: null,
    sourceTag: 'synthetic',
    domain: { xMin: -2.8, xMax: 2.8, yMin: -2.8, yMax: 2.8 },
    escapePad: 0.35,
    gradClip: null,
    defaults: { barrier: 1.0, tiltX: 0.0, tiltY: 0.0, aniso: 1.0, timeScale: 0.7, dt: 0.025, substeps: 6, tMax: 4.5 },
    formulaTex: 'f(z) = \\tfrac{b}{2}\\!\\left(z_1^2 - \\alpha z_2^2\\right) - c_1 z_1 - c_2 z_2',
    formulaText: 'f(z) = (b/2)(z₁² − α z₂²) − c₁z₁ − c₂z₂',
    seeds: [
      [-1.8, 0.22],
      [1.8, 0.22],
      [-1.8, -0.22],
      [1.8, -0.22],
      [0.35, 0.14],
      [-0.35, -0.14],
    ],
    contourMode: 'linear',
    value(z1, z2, p) {
      return 0.5 * p.barrier * (z1 * z1 - p.aniso * z2 * z2) - p.tiltX * z1 - p.tiltY * z2;
    },
    grad(z1, z2, p, out) {
      out[0] = p.barrier * z1 - p.tiltX;
      out[1] = -p.barrier * p.aniso * z2 - p.tiltY;
      return out;
    },
  },

  three_well: {
    id: 'three_well',
    repoSystem: null,
    sourceTag: 'synthetic',
    domain: { xMin: -2.8, xMax: 2.8, yMin: -2.8, yMax: 2.8 },
    escapePad: 1.6,
    gradClip: null,
    defaults: { barrier: 1.0, tiltX: 0.0, tiltY: 0.0, aniso: 1.0, timeScale: 1.0, dt: 0.03, substeps: 6, tMax: 5.5 },
    formulaTex: 'f(z) = 0.14(z_1^2 + \\alpha z_2^2) - b\\sum_{k=1}^{3} A_k e^{-\\|z-\\mu_k\\|^2/(2w^2)} - c_1 z_1 - c_2 z_2',
    formulaText: 'f(z) = 0.14(z₁² + α z₂²) − b ∑ Aₖ exp(−‖z − μₖ‖²/(2w²)) − c₁z₁ − c₂z₂',
    constantsNote: 'w = 0.65; (μₖ, Aₖ): (0, 1.35; 2.0), (−1.17, −0.68; 1.85), (1.17, −0.68; 1.7)',
    wells: [
      { x: 0.0, y: 1.35, amp: 2.0, invSig2: 1.0 / (0.65 * 0.65) },
      { x: -1.17, y: -0.68, amp: 1.85, invSig2: 1.0 / (0.65 * 0.65) },
      { x: 1.17, y: -0.68, amp: 1.7, invSig2: 1.0 / (0.65 * 0.65) },
    ],
    seeds: [
      [0.0, 0.08],
      [-0.25, -0.08],
      [0.25, -0.08],
      [-2.1, 1.4],
      [2.1, 1.4],
      [0.0, -2.2],
    ],
    contourMode: 'linear',
    value(z1, z2, p) {
      let val = 0.14 * (z1 * z1 + p.aniso * z2 * z2) - p.tiltX * z1 - p.tiltY * z2;
      for (const w of this.wells) {
        const dx = z1 - w.x;
        const dy = z2 - w.y;
        val -= p.barrier * w.amp * Math.exp(-0.5 * (dx * dx + dy * dy) * w.invSig2);
      }
      return val;
    },
    grad(z1, z2, p, out) {
      let gx = 0.28 * z1 - p.tiltX;
      let gy = 0.28 * p.aniso * z2 - p.tiltY;
      for (const w of this.wells) {
        const dx = z1 - w.x;
        const dy = z2 - w.y;
        const g = p.barrier * w.amp * Math.exp(-0.5 * (dx * dx + dy * dy) * w.invSig2) * w.invSig2;
        gx += g * dx;
        gy += g * dy;
      }
      out[0] = gx;
      out[1] = gy;
      return out;
    },
  },
};

export const PRESET_ORDER = [
  'double_well',
  'himmelblau',
  'quadratic',
  'radial_ring',
  'saddle',
  'three_well',
];

/**
 * Evaluate the effective velocity v(z) = -s * grad f(z),
 * optionally applying positive magnitude clipping (preserving descent direction).
 */
export function velocity(preset, z1, z2, params, out) {
  preset.grad(z1, z2, params, out);
  let vx = -params.timeScale * out[0];
  let vy = -params.timeScale * out[1];
  if (preset.gradClip !== null && preset.gradClip > 0) {
    const gMax = preset.gradClip * Math.max(params.timeScale, 1e-6);
    const norm = Math.hypot(vx, vy);
    if (norm > gMax) {
      const s = gMax / norm;
      vx *= s;
      vy *= s;
    }
  }
  out[0] = vx;
  out[1] = vy;
  return out;
}

/**
 * Single classical RK4 step for the autonomous ODE dz/dt = velocity(z).
 */
export function rk4Step(preset, z1, z2, params, h, tmp) {
  const k1 = velocity(preset, z1, z2, params, tmp.k1);
  const k1x = k1[0];
  const k1y = k1[1];

  const k2 = velocity(preset, z1 + 0.5 * h * k1x, z2 + 0.5 * h * k1y, params, tmp.k2);
  const k2x = k2[0];
  const k2y = k2[1];

  const k3 = velocity(preset, z1 + 0.5 * h * k2x, z2 + 0.5 * h * k2y, params, tmp.k3);
  const k3x = k3[0];
  const k3y = k3[1];

  const k4 = velocity(preset, z1 + h * k3x, z2 + h * k3y, params, tmp.k4);
  const k4x = k4[0];
  const k4y = k4[1];

  tmp.out[0] = z1 + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
  tmp.out[1] = z2 + (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
  return tmp.out;
}

/**
 * Deterministic Box-Muller Gaussian PRNG (mulberry32) for reproducible noise.
 */
export function createRng(seed) {
  let state = seed >>> 0;
  let spare = null;
  function uniform() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  return function normal() {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return val;
    }
    let u = 0;
    while (u <= 1e-12) u = uniform();
    const v = uniform();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    spare = mag * Math.sin(2.0 * Math.PI * v);
    return mag * Math.cos(2.0 * Math.PI * v);
  };
}

/**
 * Integrate a trajectory from z0 = (z1, z2) using RK4 with substeps.
 * Returns packed Float64Array buffers and monotonicity diagnostics.
 */
export function integrateTrajectory(preset, z10, z20, params, seed = 1) {
  const dt = Math.max(1e-4, Number(params.dt) || 0.02);
  const substeps = Math.max(1, Math.min(32, Math.round(Number(params.substeps) || 1)));
  const tMax = Math.max(dt, Number(params.tMax) || 5.0);
  const maxSteps = Math.min(4000, Math.ceil(tMax / dt));
  const noise = Math.max(0, Number(params.noise) || 0);
  const h = dt / substeps;
  const rng = noise > 0 ? createRng(seed) : null;

  const { xMin, xMax, yMin, yMax } = preset.domain;
  const pad = preset.escapePad;
  const xLo = xMin - pad;
  const xHi = xMax + pad;
  const yLo = yMin - pad;
  const yHi = yMax + pad;

  const tBuf = new Float64Array(maxSteps + 1);
  const zBuf = new Float64Array((maxSteps + 1) * 2);
  const fBuf = new Float64Array(maxSteps + 1);
  const gNormBuf = new Float64Array(maxSteps + 1);

  const tmp = {
    k1: new Float64Array(2),
    k2: new Float64Array(2),
    k3: new Float64Array(2),
    k4: new Float64Array(2),
    out: new Float64Array(2),
    g: new Float64Array(2),
  };

  let z1 = z10;
  let z2 = z20;
  let count = 1;
  let escaped = false;
  let maxDeltaF = 0;

  tBuf[0] = 0;
  zBuf[0] = z1;
  zBuf[1] = z2;
  fBuf[0] = preset.value(z1, z2, params);
  preset.grad(z1, z2, params, tmp.g);
  gNormBuf[0] = Math.hypot(tmp.g[0], tmp.g[1]);

  for (let i = 1; i <= maxSteps; i++) {
    let nz1 = z1;
    let nz2 = z2;
    for (let s = 0; s < substeps; s++) {
      const next = rk4Step(preset, nz1, nz2, params, h, tmp);
      nz1 = next[0];
      nz2 = next[1];
      if (!Number.isFinite(nz1) || !Number.isFinite(nz2)) {
        escaped = true;
        break;
      }
    }
    if (!escaped && noise > 0 && rng) {
      const sigma = noise * Math.sqrt(dt);
      nz1 += sigma * rng();
      nz2 += sigma * rng();
    }
    if (escaped || !Number.isFinite(nz1) || !Number.isFinite(nz2)) {
      escaped = true;
      break;
    }

    z1 = nz1;
    z2 = nz2;
    const fVal = preset.value(z1, z2, params);
    if (!Number.isFinite(fVal)) {
      escaped = true;
      break;
    }
    const df = fVal - fBuf[i - 1];
    if (df > maxDeltaF) maxDeltaF = df;

    tBuf[i] = i * dt;
    zBuf[2 * i] = z1;
    zBuf[2 * i + 1] = z2;
    fBuf[i] = fVal;
    preset.grad(z1, z2, params, tmp.g);
    gNormBuf[i] = Math.hypot(tmp.g[0], tmp.g[1]);
    count = i + 1;

    if (z1 < xLo || z1 > xHi || z2 < yLo || z2 > yHi) {
      escaped = true;
      break;
    }
  }

  return {
    count,
    t: tBuf.subarray(0, count),
    z: zBuf.subarray(0, count * 2),
    f: fBuf.subarray(0, count),
    gNorm: gNormBuf.subarray(0, count),
    escaped,
    maxDeltaF,
    finalDeltaF: fBuf[count - 1] - fBuf[0],
  };
}

/**
 * Sample f(z) on a regular grid into a Float64Array.
 */
export function samplePotentialGrid(preset, params, nx = 144, ny = 144) {
  const { xMin, xMax, yMin, yMax } = preset.domain;
  const values = new Float64Array(nx * ny);
  let minVal = Infinity;
  let maxVal = -Infinity;
  for (let j = 0; j < ny; j++) {
    const z2 = yMin + (j / (ny - 1)) * (yMax - yMin);
    const rowOffset = j * nx;
    for (let i = 0; i < nx; i++) {
      const z1 = xMin + (i / (nx - 1)) * (xMax - xMin);
      const val = preset.value(z1, z2, params);
      values[rowOffset + i] = val;
      if (val < minVal) minVal = val;
      if (val > maxVal) maxVal = val;
    }
  }
  return { nx, ny, values, minVal, maxVal };
}

/**
 * Compute central finite-difference gradient for numerical verification.
 */
export function finiteDiffGrad(preset, z1, z2, params, eps = 1e-6) {
  const dfdx = (preset.value(z1 + eps, z2, params) - preset.value(z1 - eps, z2, params)) / (2 * eps);
  const dfdy = (preset.value(z1, z2 + eps, params) - preset.value(z1, z2 - eps, params)) / (2 * eps);
  return [dfdx, dfdy];
}

/**
 * Nonlinear observation embedding D: R^2 -> R^3.
 * Maps latent coordinates z = (z1, z2) into normalized 3D observation coordinates.
 */
export function embedPoint(preset, z1, z2, params, mode, gridStats, out) {
  const { xMin, xMax, yMin, yMax } = preset.domain;
  const cx = 0.5 * (xMin + xMax);
  const cy = 0.5 * (yMin + yMax);
  const rx = 0.5 * (xMax - xMin);
  const ry = 0.5 * (yMax - yMin);
  const u = (z1 - cx) / rx; // ~[-1, 1]
  const v = (z2 - cy) / ry; // ~[-1, 1]

  if (mode === 'potential_graph') {
    const fVal = preset.value(z1, z2, params);
    const span = Math.max(1e-6, gridStats.displayMax - gridStats.minVal);
    let norm = (fVal - gridStats.minVal) / span;
    if (preset.contourMode === 'sqrt') {
      norm = Math.sqrt(Math.max(0, norm));
    }
    norm = Math.max(-0.2, Math.min(1.25, norm));
    out[0] = u * 1.45;
    out[1] = v * 1.45;
    out[2] = (norm * 2.0 - 1.0) * 0.85;
    return out;
  }

  // Smooth nonlinear curved manifold embedding independent of f(z)
  const us = u * 1.45;
  const vs = v * 1.45;
  out[0] = us + 0.16 * Math.sin(1.7 * vs);
  out[1] = vs + 0.16 * Math.cos(1.7 * us);
  out[2] = 0.42 * Math.sin(1.5 * us) * Math.cos(1.4 * vs) + 0.14 * (us * us - vs * vs);
  return out;
}

/**
 * Compute robust display max percentile (e.g., 92nd) for visualizing steep potentials
 * like Himmelblau without washing out low-energy basins.
 */
export function computeDisplayStats(grid, quantile = 0.94) {
  const n = grid.values.length;
  const stride = Math.max(1, Math.floor(n / 2000));
  const sample = [];
  for (let i = 0; i < n; i += stride) {
    const v = grid.values[i];
    if (Number.isFinite(v)) sample.push(v);
  }
  sample.sort((a, b) => a - b);
  const idx = Math.min(sample.length - 1, Math.max(0, Math.floor(quantile * (sample.length - 1))));
  const displayMax = sample.length ? Math.max(grid.minVal + 1e-6, sample[idx]) : grid.maxVal;
  return { minVal: grid.minVal, maxVal: grid.maxVal, displayMax };
}

/**
 * Compute contour levels nicely spaced for the given potential and range.
 */
export function computeContourLevels(preset, stats, count = 16) {
  const { minVal, displayMax } = stats;
  const span = Math.max(1e-6, displayMax - minVal);
  const levels = new Float64Array(count);
  for (let i = 1; i <= count; i++) {
    const q = i / (count + 1);
    if (preset.contourMode === 'sqrt') {
      // Cluster more contours near the basins for steep potentials like Himmelblau
      levels[i - 1] = minVal + span * (q * q);
    } else {
      levels[i - 1] = minVal + span * q;
    }
  }
  return levels;
}

/**
 * Extract line segments for scalar field isolines using marching squares.
 * Returns a Float64Array of [x0, y0, x1, y1, ...] in normalized grid coordinates [0, 1]^2.
 */
export function marchingSquaresSegments(grid, level) {
  const { nx, ny, values } = grid;
  const segs = [];
  const invX = 1 / (nx - 1);
  const invY = 1 / (ny - 1);

  function interp(v0, v1) {
    const d = v1 - v0;
    if (Math.abs(d) < 1e-12) return 0.5;
    return Math.max(0, Math.min(1, (level - v0) / d));
  }

  for (let j = 0; j < ny - 1; j++) {
    const row0 = j * nx;
    const row1 = (j + 1) * nx;
    for (let i = 0; i < nx - 1; i++) {
      const v00 = values[row0 + i];     // bottom-left
      const v10 = values[row0 + i + 1]; // bottom-right
      const v11 = values[row1 + i + 1]; // top-right
      const v01 = values[row1 + i];     // top-left

      let mask = 0;
      if (v00 >= level) mask |= 1;
      if (v10 >= level) mask |= 2;
      if (v11 >= level) mask |= 4;
      if (v01 >= level) mask |= 8;
      if (mask === 0 || mask === 15) continue;

      const x0 = i * invX;
      const y0 = j * invY;

      // Edge midpoints: 0=bottom, 1=right, 2=top, 3=left
      const bx = x0 + interp(v00, v10) * invX;
      const by = y0;
      const rx = x0 + invX;
      const ry = y0 + interp(v10, v11) * invY;
      const tx = x0 + interp(v01, v11) * invX;
      const ty = y0 + invY;
      const lx = x0;
      const ly = y0 + interp(v00, v01) * invY;

      const push = (ax, ay, cx, cy) => segs.push(ax, ay, cx, cy);
      switch (mask) {
        case 1:
        case 14:
          push(lx, ly, bx, by);
          break;
        case 2:
        case 13:
          push(bx, by, rx, ry);
          break;
        case 3:
        case 12:
          push(lx, ly, rx, ry);
          break;
        case 4:
        case 11:
          push(rx, ry, tx, ty);
          break;
        case 5: {
          const center = 0.25 * (v00 + v10 + v11 + v01);
          if (center >= level) {
            push(lx, ly, tx, ty);
            push(bx, by, rx, ry);
          } else {
            push(lx, ly, bx, by);
            push(rx, ry, tx, ty);
          }
          break;
        }
        case 6:
        case 9:
          push(bx, by, tx, ty);
          break;
        case 7:
        case 8:
          push(lx, ly, tx, ty);
          break;
        case 10: {
          const center = 0.25 * (v00 + v10 + v11 + v01);
          if (center >= level) {
            push(lx, ly, bx, by);
            push(rx, ry, tx, ty);
          } else {
            push(lx, ly, tx, ty);
            push(bx, by, rx, ry);
          }
          break;
        }
        default:
          break;
      }
    }
  }
  return new Float64Array(segs);
}
