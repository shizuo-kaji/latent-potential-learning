/**
 * Main controller for the latent potential gradient-flow interactive demo.
 * Zero-build ES2022 module. All dynamic text written via textContent.
 */

import { exportTrajectoriesCsv, parseTrajectoryCsv } from './csv.js';
import { STRINGS } from './i18n.js';
import { DEFAULT_PARAMS, integrateTrajectory, PRESET_ORDER, PRESETS } from './potentials.js';
import { EnergyRenderer, LatentRenderer, ObservedRenderer } from './render.js';

const MAX_TRAJECTORIES = 24;

const state = {
  lang: 'en',
  presetId: 'double_well',
  params: { ...DEFAULT_PARAMS, ...PRESETS.double_well.defaults },
  embedMode: 'curved_manifold',
  showField: true,
  showContours: true,
  showCsv: true,
  seeds: PRESETS.double_well.seeds.map((pt) => [pt[0], pt[1]]),
  trajectories: [],
  csvTrajectories: [],
  csvStatus: null, // { type: 'ok'|'err', key?: string, name?, nTraj?, cols?, truncated? }
  simTime: 0,
  playing: true,
  hoverWorld: null,
  gridStats: null,
  seedCounter: 1,
};

const el = {
  langEn: document.getElementById('lang-en'),
  langJa: document.getElementById('lang-ja'),
  presetSelect: document.getElementById('preset-select'),
  presetBadge: document.getElementById('preset-badge'),
  formulaBox: document.getElementById('formula-box'),
  constantsNote: document.getElementById('constants-note'),
  clipNote: document.getElementById('clip-note'),
  embedSelect: document.getElementById('embed-select'),

  barrier: document.getElementById('param-barrier'),
  tiltX: document.getElementById('param-tilt-x'),
  tiltY: document.getElementById('param-tilt-y'),
  aniso: document.getElementById('param-aniso'),
  timeScale: document.getElementById('param-time-scale'),
  dt: document.getElementById('param-dt'),
  substeps: document.getElementById('param-substeps'),
  noise: document.getElementById('param-noise'),

  valBarrier: document.getElementById('val-barrier'),
  valTiltX: document.getElementById('val-tilt-x'),
  valTiltY: document.getElementById('val-tilt-y'),
  valAniso: document.getElementById('val-aniso'),
  valTimeScale: document.getElementById('val-time-scale'),
  valDt: document.getElementById('val-dt'),
  valSubsteps: document.getElementById('val-substeps'),
  valNoise: document.getElementById('val-noise'),

  toggleField: document.getElementById('toggle-field'),
  toggleContours: document.getElementById('toggle-contours'),
  toggleShowCsv: document.getElementById('toggle-show-csv'),

  btnPlay: document.getElementById('btn-play'),
  btnReset: document.getElementById('btn-reset'),
  btnSeeds: document.getElementById('btn-seeds'),
  btnClear: document.getElementById('btn-clear'),
  btnExportCsv: document.getElementById('btn-export-csv'),
  btnClearCsv: document.getElementById('btn-clear-csv'),
  csvInput: document.getElementById('csv-input'),
  csvDropzone: document.getElementById('csv-dropzone'),
  csvStatus: document.getElementById('csv-status'),

  statTrajs: document.getElementById('stat-trajs'),
  statTime: document.getElementById('stat-time'),
  statMaxDf: document.getElementById('stat-max-df'),
  statStatus: document.getElementById('stat-status'),

  latentCanvas: document.getElementById('latent-canvas'),
  observedCanvas: document.getElementById('observed-canvas'),
  energyCanvas: document.getElementById('energy-canvas'),
};

const latentRenderer = new LatentRenderer(el.latentCanvas);
const observedRenderer = new ObservedRenderer(el.observedCanvas);
const energyRenderer = new EnergyRenderer(el.energyCanvas);

function S() {
  return STRINGS[state.lang];
}

function preset() {
  return PRESETS[state.presetId];
}

function populatePresetOptions() {
  const s = S();
  const prev = state.presetId;
  el.presetSelect.textContent = '';
  for (const id of PRESET_ORDER) {
    const opt = document.createElement('option');
    opt.value = id;
    opt.textContent = s.presets[id];
    el.presetSelect.appendChild(opt);
  }
  el.presetSelect.value = prev;
}

function renderFormula() {
  const p = preset();
  const tex = p.formulaTex;
  if (window.katex && typeof window.katex.render === 'function') {
    try {
      window.katex.render(tex, el.formulaBox, { throwOnError: false, displayMode: false });
      return;
    } catch {
      // Fallback below
    }
  }
  el.formulaBox.textContent = p.formulaText || tex;
}

function applyI18n() {
  const s = S();
  document.documentElement.lang = state.lang;
  document.title = s.pageTitle;
  el.langEn.classList.toggle('active', state.lang === 'en');
  el.langJa.classList.toggle('active', state.lang === 'ja');

  document.querySelectorAll('[data-i18n]').forEach((node) => {
    const key = node.getAttribute('data-i18n');
    if (key && typeof s[key] === 'string') {
      node.textContent = s[key];
    }
  });

  populatePresetOptions();
  updatePresetMeta();
  updatePlayButton();
  updateCsvStatus();
  updateStats();
}

function updatePresetMeta() {
  const p = preset();
  const s = S();
  const isRepo = p.sourceTag === 'repo';
  el.presetBadge.textContent = isRepo ? s.sourceRepo : s.sourceSynthetic;
  el.presetBadge.classList.toggle('badge-repo', isRepo);
  el.presetBadge.classList.toggle('badge-synth', !isRepo);
  el.clipNote.hidden = p.gradClip === null;
  if (p.constantsNote) {
    el.constantsNote.textContent = p.constantsNote;
    el.constantsNote.hidden = false;
  } else {
    el.constantsNote.textContent = '';
    el.constantsNote.hidden = true;
  }
  renderFormula();
}

function updatePlayButton() {
  el.btnPlay.textContent = state.playing ? S().btnPause : S().btnPlay;
}

function syncSlidersFromParams() {
  const p = state.params;
  el.barrier.value = String(p.barrier);
  el.tiltX.value = String(p.tiltX);
  el.tiltY.value = String(p.tiltY);
  el.aniso.value = String(p.aniso);
  el.timeScale.value = String(p.timeScale);
  el.dt.value = String(p.dt);
  el.substeps.value = String(p.substeps);
  el.noise.value = String(p.noise);

  el.valBarrier.textContent = p.barrier.toFixed(2);
  el.valTiltX.textContent = p.tiltX.toFixed(2);
  el.valTiltY.textContent = p.tiltY.toFixed(2);
  el.valAniso.textContent = p.aniso.toFixed(2);
  el.valTimeScale.textContent = p.timeScale.toFixed(2);
  el.valDt.textContent = p.dt.toFixed(3);
  el.valSubsteps.textContent = String(p.substeps);
  el.valNoise.textContent = p.noise.toFixed(2);
}

function recomputeTrajectories() {
  const p = preset();
  state.trajectories = state.seeds.map((pt, idx) =>
    integrateTrajectory(p, pt[0], pt[1], state.params, 1000 + idx * 97 + state.seedCounter)
  );
  updateStats();
}

function updateStats() {
  const s = S();
  el.statTrajs.textContent = String(state.trajectories.length);
  el.statTime.textContent = state.simTime.toFixed(2);

  if (state.trajectories.length === 0) {
    el.statMaxDf.textContent = s.statusNone;
    el.statStatus.textContent = s.statusNone;
    el.statStatus.className = 'stat-value';
    return;
  }

  let worstDf = 0;
  let anyEscaped = false;
  for (const tr of state.trajectories) {
    if (tr.maxDeltaF > worstDf) worstDf = tr.maxDeltaF;
    if (tr.escaped) anyEscaped = true;
  }
  el.statMaxDf.textContent = worstDf <= 1e-12 ? '0.00e+0' : worstDf.toExponential(2);

  if (state.params.noise > 0) {
    el.statStatus.textContent = s.statusNoise;
    el.statStatus.className = 'stat-value stat-warn';
  } else if (worstDf <= 1e-7) {
    el.statStatus.textContent = anyEscaped ? `${s.statusMonotone} (${s.statusEscaped})` : s.statusMonotone;
    el.statStatus.className = 'stat-value stat-ok';
  } else {
    el.statStatus.textContent = `Δf > 0 (${worstDf.toExponential(1)})`;
    el.statStatus.className = 'stat-value stat-warn';
  }
}

function updateCsvStatus() {
  const s = S();
  const st = state.csvStatus;
  if (!st) {
    el.csvStatus.textContent = '';
    el.csvStatus.className = 'csv-status';
    return;
  }
  if (st.type === 'ok') {
    el.csvStatus.textContent = s.csvLoaded(st.name, st.nTraj, st.cols) + (st.truncated ? s.csvTruncated : '');
    el.csvStatus.className = 'csv-status ok';
  } else {
    const map = {
      CSV_EMPTY: s.csvErrEmpty,
      CSV_TOO_LARGE: s.csvErrTooLarge,
      CSV_MISSING_COLS: s.csvErrMissingCols,
      CSV_BAD_NUMBER: s.csvErrBadNumber,
    };
    el.csvStatus.textContent = map[st.key] || s.csvErrEmpty;
    el.csvStatus.className = 'csv-status err';
  }
}

function maxTrajectoryTime() {
  let m = state.params.tMax;
  for (const tr of state.trajectories) {
    if (tr.count > 0 && tr.t[tr.count - 1] > m) m = tr.t[tr.count - 1];
  }
  return m;
}

function drawAll() {
  const renderState = {
    preset: preset(),
    params: state.params,
    trajectories: state.trajectories,
    csvTrajectories: state.csvTrajectories,
    simTime: state.simTime,
    embedMode: state.embedMode,
    showField: state.showField,
    showContours: state.showContours,
    showCsv: state.showCsv,
    hoverWorld: state.hoverWorld,
    gridStats: state.gridStats,
    strings: S(),
  };

  state.gridStats = latentRenderer.render(renderState);
  renderState.gridStats = state.gridStats;
  observedRenderer.render(renderState);
  energyRenderer.render(renderState);
}

function selectPreset(id) {
  if (!PRESETS[id]) return;
  state.presetId = id;
  const p = PRESETS[id];
  state.params = { ...DEFAULT_PARAMS, ...p.defaults, noise: 0.0 };
  state.seeds = p.seeds.map((pt) => [pt[0], pt[1]]);
  state.simTime = 0;
  state.playing = true;
  latentRenderer.invalidateField();
  syncSlidersFromParams();
  updatePresetMeta();
  updatePlayButton();
  recomputeTrajectories();
  drawAll();
}

function addTrajectoryAt(z1, z2, resetClock = false) {
  if (state.seeds.length >= MAX_TRAJECTORIES) {
    state.seeds.shift();
  }
  state.seeds.push([z1, z2]);
  const tr = integrateTrajectory(preset(), z1, z2, state.params, 1000 + state.seedCounter * 97);
  state.seedCounter++;
  if (state.trajectories.length >= MAX_TRAJECTORIES) {
    state.trajectories.shift();
  }
  state.trajectories.push(tr);
  if (resetClock || state.simTime >= state.params.tMax * 0.98) {
    state.simTime = 0;
  }
  state.playing = true;
  updatePlayButton();
  updateStats();
  drawAll();
}

async function handleCsvFile(file) {
  if (!file) return;
  if (file.size > 2 * 1024 * 1024) {
    state.csvStatus = { type: 'err', key: 'CSV_TOO_LARGE' };
    updateCsvStatus();
    return;
  }
  try {
    const text = await file.text();
    const parsed = parseTrajectoryCsv(text, file.name);
    state.csvTrajectories = parsed.trajectories;
    state.showCsv = true;
    el.toggleShowCsv.checked = true;
    state.csvStatus = {
      type: 'ok',
      name: parsed.fileName,
      nTraj: parsed.trajectories.length,
      cols: parsed.columns,
      truncated: parsed.truncated,
    };
  } catch (err) {
    state.csvStatus = { type: 'err', key: err instanceof Error ? err.message : 'CSV_EMPTY' };
  }
  updateCsvStatus();
  drawAll();
}

function wireEvents() {
  el.langEn.addEventListener('click', () => {
    state.lang = 'en';
    applyI18n();
    drawAll();
  });
  el.langJa.addEventListener('click', () => {
    state.lang = 'ja';
    applyI18n();
    drawAll();
  });

  el.presetSelect.addEventListener('change', () => selectPreset(el.presetSelect.value));
  el.embedSelect.addEventListener('change', () => {
    state.embedMode = el.embedSelect.value;
    drawAll();
  });

  const sliderBindings = [
    [el.barrier, 'barrier', true],
    [el.tiltX, 'tiltX', true],
    [el.tiltY, 'tiltY', true],
    [el.aniso, 'aniso', true],
    [el.timeScale, 'timeScale', false],
    [el.dt, 'dt', false],
    [el.substeps, 'substeps', false],
    [el.noise, 'noise', false],
  ];
  for (const [input, key, invalidatesField] of sliderBindings) {
    input.addEventListener('input', () => {
      state.params[key] = key === 'substeps' ? Math.round(Number(input.value)) : Number(input.value);
      syncSlidersFromParams();
      if (invalidatesField) latentRenderer.invalidateField();
      recomputeTrajectories();
      drawAll();
    });
  }

  el.toggleField.addEventListener('change', () => {
    state.showField = el.toggleField.checked;
    drawAll();
  });
  el.toggleContours.addEventListener('change', () => {
    state.showContours = el.toggleContours.checked;
    drawAll();
  });
  el.toggleShowCsv.addEventListener('change', () => {
    state.showCsv = el.toggleShowCsv.checked;
    drawAll();
  });

  el.btnPlay.addEventListener('click', () => {
    if (state.trajectories.length === 0) {
      state.playing = false;
      updatePlayButton();
      return;
    }
    if (!state.playing && state.simTime >= maxTrajectoryTime() - 1e-4) {
      state.simTime = 0;
    }
    state.playing = !state.playing;
    updatePlayButton();
  });
  el.btnReset.addEventListener('click', () => {
    state.simTime = 0;
    state.playing = state.trajectories.length > 0;
    observedRenderer.resetView();
    updatePlayButton();
    updateStats();
    drawAll();
  });
  el.btnSeeds.addEventListener('click', () => {
    state.seeds = preset().seeds.map((pt) => [pt[0], pt[1]]);
    state.simTime = 0;
    state.playing = true;
    recomputeTrajectories();
    updatePlayButton();
    drawAll();
  });
  el.btnClear.addEventListener('click', () => {
    state.seeds = [];
    state.trajectories = [];
    state.simTime = 0;
    state.playing = false;
    updatePlayButton();
    updateStats();
    drawAll();
  });
  el.btnExportCsv.addEventListener('click', () => {
    if (state.trajectories.length === 0) return;
    const csvText = exportTrajectoriesCsv(state.trajectories);
    const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `latent_${state.presetId}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 500);
  });
  el.btnClearCsv.addEventListener('click', () => {
    state.csvTrajectories = [];
    state.csvStatus = null;
    el.csvInput.value = '';
    updateCsvStatus();
    drawAll();
  });

  // CSV file input & drag-drop
  el.csvInput.addEventListener('change', () => {
    const file = el.csvInput.files && el.csvInput.files[0];
    el.csvInput.value = '';
    handleCsvFile(file);
  });
  el.csvDropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    el.csvDropzone.classList.add('dragover');
  });
  el.csvDropzone.addEventListener('dragleave', () => {
    el.csvDropzone.classList.remove('dragover');
  });
  el.csvDropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    el.csvDropzone.classList.remove('dragover');
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    handleCsvFile(file);
  });

  // Latent canvas pointer interaction: click or drag to launch trajectory
  let draggingSeed = false;
  let lastDragLaunch = 0;
  const stopDraggingSeed = (e) => {
    draggingSeed = false;
    if (e && el.latentCanvas.hasPointerCapture(e.pointerId)) {
      el.latentCanvas.releasePointerCapture(e.pointerId);
    }
  };
  el.latentCanvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const pt = latentRenderer.clientToWorld(e.clientX, e.clientY, preset());
    if (!pt) return;
    draggingSeed = true;
    lastDragLaunch = performance.now();
    el.latentCanvas.setPointerCapture(e.pointerId);
    addTrajectoryAt(pt[0], pt[1], true);
  });
  el.latentCanvas.addEventListener('pointermove', (e) => {
    const pt = latentRenderer.clientToWorld(e.clientX, e.clientY, preset());
    state.hoverWorld = pt;
    if (draggingSeed && pt && performance.now() - lastDragLaunch > 180) {
      lastDragLaunch = performance.now();
      addTrajectoryAt(pt[0], pt[1], false);
      return;
    }
    if (!state.playing) drawAll();
  });
  el.latentCanvas.addEventListener('pointerup', stopDraggingSeed);
  el.latentCanvas.addEventListener('pointercancel', stopDraggingSeed);
  el.latentCanvas.addEventListener('lostpointercapture', () => {
    draggingSeed = false;
  });
  el.latentCanvas.addEventListener('pointerleave', () => {
    state.hoverWorld = null;
    if (!state.playing) drawAll();
  });

  // 3D observation canvas drag to rotate
  let rotating = false;
  let lastX = 0;
  let lastY = 0;
  const stopRotating = (e) => {
    rotating = false;
    if (e && el.observedCanvas.hasPointerCapture(e.pointerId)) {
      el.observedCanvas.releasePointerCapture(e.pointerId);
    }
  };
  el.observedCanvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    rotating = true;
    lastX = e.clientX;
    lastY = e.clientY;
    el.observedCanvas.setPointerCapture(e.pointerId);
  });
  el.observedCanvas.addEventListener('pointermove', (e) => {
    if (!rotating) return;
    observedRenderer.rotateBy(e.clientX - lastX, e.clientY - lastY);
    lastX = e.clientX;
    lastY = e.clientY;
    if (!state.playing) drawAll();
  });
  el.observedCanvas.addEventListener('pointerup', stopRotating);
  el.observedCanvas.addEventListener('pointercancel', stopRotating);
  el.observedCanvas.addEventListener('lostpointercapture', () => {
    rotating = false;
  });

  window.addEventListener('resize', () => drawAll());
}

let lastFrame = performance.now();
function tick(now) {
  const dtWall = Math.min(0.05, (now - lastFrame) / 1000);
  lastFrame = now;

  if (state.playing && state.trajectories.length > 0) {
    const tEnd = maxTrajectoryTime();
    const speed = state.presetId === 'himmelblau' ? 0.55 : 1.15;
    state.simTime += dtWall * speed;
    if (state.simTime >= tEnd) {
      state.simTime = tEnd;
      state.playing = false;
      updatePlayButton();
    }
    el.statTime.textContent = state.simTime.toFixed(2);
    drawAll();
  }

  requestAnimationFrame(tick);
}

// Initialize
syncSlidersFromParams();
applyI18n();
recomputeTrajectories();
wireEvents();
drawAll();
requestAnimationFrame(tick);
