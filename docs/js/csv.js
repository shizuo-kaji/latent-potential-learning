/**
 * Strict client-side CSV trajectory parser and serializer.
 * No network calls. Pure ES2022 module (testable in Node).
 *
 * Supported column schemas (case-insensitive headers):
 *   1. Repository format: traj_id, index, t, x0, x1, ...
 *   2. Simple 2D pairs:   z1, z2  (or x, y)  with optional t, traj_id, index
 */

const MAX_BYTES = 2 * 1024 * 1024; // 2 MiB
const MAX_ROWS = 20000;
const MAX_TRAJS = 60;
const MAX_LABEL_LEN = 48;

export function sanitizeLabel(raw, fallback = 'csv') {
  if (typeof raw !== 'string') return fallback;
  const cleaned = raw
    .replace(/[\u0000-\u001f\u007f<>'"&]/g, '')
    .trim()
    .slice(0, MAX_LABEL_LEN);
  return cleaned || fallback;
}

function splitCsvLine(line) {
  const fields = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (i + 1 < line.length && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      fields.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  fields.push(cur.trim());
  return fields;
}

/**
 * Detect 2D coordinate column indices and optional metadata columns.
 */
function detectColumns(headers) {
  const norm = headers.map((h) => h.trim().toLowerCase());
  const find = (names) => {
    for (const name of names) {
      const idx = norm.indexOf(name);
      if (idx !== -1) return idx;
    }
    return -1;
  };

  let c0 = find(['z1', 'z_1']);
  let c1 = find(['z2', 'z_2']);
  if (c0 === -1 || c1 === -1) {
    c0 = find(['x0', 'x_0']);
    c1 = find(['x1', 'x_1']);
  }
  if (c0 === -1 || c1 === -1) {
    c0 = find(['x']);
    c1 = find(['y']);
  }
  if (c0 === -1 || c1 === -1) {
    // Allow headerless-style fallback only if exactly 2 numeric columns? No, require named headers.
    return null;
  }

  return {
    c0,
    c1,
    col0Name: sanitizeLabel(headers[c0], 'c0'),
    col1Name: sanitizeLabel(headers[c1], 'c1'),
    tCol: find(['t', 'time']),
    trajCol: find(['traj_id', 'trajectory', 'id']),
    idxCol: find(['index', 'idx', 'step']),
  };
}

/**
 * Parse CSV text into an array of trajectory objects:
 *   { label: string, t: Float64Array, z: Float64Array, count: number }
 */
export function parseTrajectoryCsv(text, fileName = 'imported.csv') {
  if (typeof text !== 'string') {
    throw new Error('CSV_EMPTY');
  }
  if (text.length > MAX_BYTES) {
    throw new Error('CSV_TOO_LARGE');
  }

  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) {
    throw new Error('CSV_EMPTY');
  }

  const rawHeaders = splitCsvLine(lines[0]);
  const cols = detectColumns(rawHeaders);
  if (!cols) {
    throw new Error('CSV_MISSING_COLS');
  }

  const maxRowIdx = Math.min(lines.length, MAX_ROWS + 1);
  const groups = new Map();
  let parsedRows = 0;
  let droppedTraj = false;

  for (let i = 1; i < maxRowIdx; i++) {
    const fields = splitCsvLine(lines[i]);
    if (fields.length <= Math.max(cols.c0, cols.c1)) continue;

    if (fields[cols.c0] === '' || fields[cols.c1] === '') {
      throw new Error('CSV_BAD_NUMBER');
    }
    const v0 = Number(fields[cols.c0]);
    const v1 = Number(fields[cols.c1]);
    if (!Number.isFinite(v0) || !Number.isFinite(v1)) {
      throw new Error('CSV_BAD_NUMBER');
    }

    const rawTid = cols.trajCol !== -1 && fields[cols.trajCol] !== undefined ? fields[cols.trajCol] : '0';
    const tid = sanitizeLabel(rawTid, '0');

    let stepIdx = parsedRows;
    if (cols.idxCol !== -1 && fields[cols.idxCol] !== undefined && fields[cols.idxCol] !== '') {
      const iv = Number(fields[cols.idxCol]);
      if (!Number.isFinite(iv)) throw new Error('CSV_BAD_NUMBER');
      stepIdx = iv;
    }

    let tVal = null;
    if (cols.tCol !== -1 && fields[cols.tCol] !== undefined && fields[cols.tCol] !== '') {
      const tv = Number(fields[cols.tCol]);
      if (!Number.isFinite(tv)) throw new Error('CSV_BAD_NUMBER');
      tVal = tv;
    }

    if (!groups.has(tid)) {
      if (groups.size >= MAX_TRAJS) {
        droppedTraj = true;
        continue;
      }
      groups.set(tid, []);
    }
    groups.get(tid).push({ stepIdx, tVal, v0, v1 });
    parsedRows++;
  }

  if (parsedRows === 0 || groups.size === 0) {
    throw new Error('CSV_EMPTY');
  }

  const safeName = sanitizeLabel(fileName, 'imported.csv');
  const trajectories = [];

  for (const [tid, rows] of groups.entries()) {
    const n = rows.length;
    const tPresentCount = rows.filter((r) => r.tVal !== null).length;
    if (tPresentCount > 0 && tPresentCount < n) {
      throw new Error('CSV_BAD_NUMBER');
    }
    const hasExplicitTime = tPresentCount === n;
    if (hasExplicitTime) {
      rows.sort((a, b) => (a.tVal - b.tVal) || (a.stepIdx - b.stepIdx));
    } else {
      rows.sort((a, b) => a.stepIdx - b.stepIdx);
    }

    const tArr = new Float64Array(n);
    const zArr = new Float64Array(n * 2);

    const t0 = hasExplicitTime ? rows[0].tVal : 0;
    for (let k = 0; k < n; k++) {
      tArr[k] = hasExplicitTime ? rows[k].tVal - t0 : k * 0.05;
      zArr[2 * k] = rows[k].v0;
      zArr[2 * k + 1] = rows[k].v1;
    }

    trajectories.push({
      label: groups.size === 1 ? safeName : `${safeName} #${tid}`,
      t: tArr,
      z: zArr,
      count: n,
      truncated: lines.length - 1 > MAX_ROWS,
    });
  }

  return {
    fileName: safeName,
    columns: [cols.col0Name, cols.col1Name],
    trajectories,
    truncated: lines.length - 1 > MAX_ROWS || droppedTraj,
  };
}

/**
 * Serialize trajectories into the repository's CSV schema:
 *   traj_id,index,t,x0,x1
 */
export function exportTrajectoriesCsv(trajectories) {
  const out = ['traj_id,index,t,x0,x1'];
  for (let tid = 0; tid < trajectories.length; tid++) {
    const tr = trajectories[tid];
    const stride = Math.max(1, Math.floor(tr.count / 120));
    let idx = 0;
    for (let i = 0; i < tr.count; i += stride) {
      out.push(`${tid},${idx},${tr.t[i].toFixed(6)},${tr.z[2 * i].toFixed(6)},${tr.z[2 * i + 1].toFixed(6)}`);
      idx++;
    }
    if ((tr.count - 1) % stride !== 0 && tr.count > 1) {
      const last = tr.count - 1;
      out.push(`${tid},${idx},${tr.t[last].toFixed(6)},${tr.z[2 * last].toFixed(6)},${tr.z[2 * last + 1].toFixed(6)}`);
    }
  }
  return out.join('\n') + '\n';
}
