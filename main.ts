// Nonogram solver, written from scratch for this competition.
// Method: exact line solving by dynamic programming over block states
// (no placement enumeration), propagation to a fixed point, full
// probing, then depth-first backtracking with a most-constrained
// branching choice. All budgets are counted in work (nodes / probes),
// never in wall-clock time, so two runs produce identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets (nodes = one propagate call inside search; probes counted too).
const NODE_LIMIT_SMALL = 6000;
const NODE_LIMIT_MED = 20000;
const NODE_LIMIT_LARGE = 60000;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const W = Number(parts[0]);
  const H = Number(parts[1]);
  const clue = (l) => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

// ---- Line solver setup (cached per clue list) ----
// A state is (j, k): block j is the current block (j == m means all done),
// k is how many cells of that block have been placed so far (0 = between blocks).
// Transitions: place 0 ends a finished block or stays between blocks;
// place 1 continues / starts a block.
const setupCache = new Map();
function lineSetup(clues) {
  const key = clues.join(',');
  let s = setupCache.get(key);
  if (s) return s;
  const m = clues.length;
  const idxOf = [];
  const sJ = [];
  const sK = [];
  for (let j = 0; j <= m; j++) {
    idxOf.push([]);
    const top = j < m ? clues[j] : 0;
    for (let k = 0; k <= top; k++) {
      idxOf[j][k] = sJ.length;
      sJ.push(j);
      sK.push(k);
    }
  }
  const S = sJ.length;
  const t0 = new Int32Array(S).fill(-1);
  const t1 = new Int32Array(S).fill(-1);
  for (let i = 0; i < S; i++) {
    const j = sJ[i];
    const k = sK[i];
    if (k === 0) {
      t0[i] = idxOf[j][0];
    } else if (j < m && k === clues[j]) {
      t0[i] = idxOf[j + 1][0];
    }
    if (j < m && k < clues[j]) {
      t1[i] = idxOf[j][k + 1];
    }
  }
  const accept = new Uint8Array(S);
  accept[idxOf[m][0]] = 1;
  if (m > 0) accept[idxOf[m - 1][clues[m - 1]]] = 1;
  s = { m, S, t0, t1, accept, start: idxOf[0][0] };
  setupCache.set(key, s);
  return s;
}

// Reusable flat DP buffers (single-threaded use only): fw/bw hold
// (n+1) x S bytes each. Avoids allocating dozens of arrays per line solve.
const DP_MAX_N = 80;
const DP_MAX_S = 256;
const fwBuf = new Uint8Array((DP_MAX_N + 1) * DP_MAX_S);
const bwBuf = new Uint8Array((DP_MAX_N + 1) * DP_MAX_S);

// Solve one line exactly. `known` holds -1/0/1 per cell; `forced` is
// filled with -1/0/1 (cells forced in every consistent placement).
// Returns 0 ok, -1 contradiction.
function solveLine(clues, known, forced) {
  const n = known.length;
  const st = lineSetup(clues);
  const S = st.S;
  const fw = fwBuf;
  const bw = bwBuf;
  for (let i = 0; i <= n; i++) {
    fw.fill(0, i * S, (i + 1) * S);
    bw.fill(0, i * S, (i + 1) * S);
  }
  fw[st.start] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nxtBase = (i + 1) * S;
    const kv = known[i];
    for (let sIdx = 0; sIdx < S; sIdx++) {
      if (!fw[base + sIdx]) continue;
      if (kv !== 1) {
        const d = st.t0[sIdx];
        if (d >= 0) fw[nxtBase + d] = 1;
      }
      if (kv !== 0) {
        const d = st.t1[sIdx];
        if (d >= 0) fw[nxtBase + d] = 1;
      }
    }
  }
  for (let sIdx = 0; sIdx < S; sIdx++) bw[n * S + sIdx] = st.accept[sIdx];
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const nxtBase = (i + 1) * S;
    const kv = known[i];
    for (let sIdx = 0; sIdx < S; sIdx++) {
      let ok = 0;
      if (kv !== 1) {
        const d = st.t0[sIdx];
        if (d >= 0 && bw[nxtBase + d]) ok = 1;
      }
      if (!ok && kv !== 0) {
        const d = st.t1[sIdx];
        if (d >= 0 && bw[nxtBase + d]) ok = 1;
      }
      bw[base + sIdx] = ok;
    }
  }
  // Any accepting state reachable at the end?
  let anyEnd = 0;
  for (let sIdx = 0; sIdx < S; sIdx++) if (fw[n * S + sIdx] && st.accept[sIdx]) { anyEnd = 1; break; }
  if (!anyEnd) return -1;
  for (let i = 0; i < n; i++) {
    let can0 = 0;
    let can1 = 0;
    const base = i * S;
    const nxtBase = (i + 1) * S;
    const kv = known[i];
    for (let sIdx = 0; sIdx < S; sIdx++) {
      if (!fw[base + sIdx]) continue;
      if (kv !== 1) {
        const d = st.t0[sIdx];
        if (d >= 0 && bw[nxtBase + d]) can0 = 1;
      }
      if (kv !== 0) {
        const d = st.t1[sIdx];
        if (d >= 0 && bw[nxtBase + d]) can1 = 1;
      }
      if (can0 && can1) break;
    }
    if (!can0 && !can1) return -1;
    forced[i] = can0 && can1 ? -1 : can1 ? 1 : 0;
  }
  return 0;
}

// Propagate all lines to a fixed point. Returns -1 contradiction,
// 0 not solved, 1 solved. `work` counts line solves for budgeting.
// When seedY/seedX are given, only that row and column start dirty:
// callers use this for a grid that was already at a fixed point with
// one cell changed, so a trial costs a cascade, not a full re-solve.
function propagate(grid, W, H, rows, cols, work, seedY, seedX) {
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const queue = [];
  if (seedY !== undefined && seedY >= 0) {
    rowDirty[seedY] = 1;
    queue.push(seedY);
    if (seedX === -1) {
      // A whole row changed: every column starts dirty.
      colDirty.fill(1);
      for (let x = 0; x < W; x++) queue.push(H + x);
    } else {
      colDirty[seedX] = 1;
      queue.push(H + seedX);
    }
  } else {
    rowDirty.fill(1);
    colDirty.fill(1);
    for (let y = 0; y < H; y++) queue.push(y);
    for (let x = 0; x < W; x++) queue.push(H + x);
  }
  const line = new Int8Array(Math.max(W, H));
  const forced = new Int8Array(Math.max(W, H));
  let head = 0;
  while (head < queue.length) {
    const code = queue[head++];
    if (code >= H) {
      const idx = code - H;
      if (!colDirty[idx]) continue;
      colDirty[idx] = 0;
      const n = H;
      for (let y = 0; y < n; y++) line[y] = grid[y * W + idx];
      if (work) work.lines++;
      if (solveLine(cols[idx], line.subarray(0, n), forced) < 0) return -1;
      for (let y = 0; y < n; y++) {
        const f = forced[y];
        if (f < 0) continue;
        const p = y * W + idx;
        if (grid[p] < 0) {
          grid[p] = f;
          if (!rowDirty[y]) { rowDirty[y] = 1; queue.push(y); }
        } else if (grid[p] !== f) {
          return -1;
        }
      }
    } else {
      const idx = code;
      if (!rowDirty[idx]) continue;
      rowDirty[idx] = 0;
      const n = W;
      const base = idx * W;
      for (let x = 0; x < n; x++) line[x] = grid[base + x];
      if (work) work.lines++;
      if (solveLine(rows[idx], line.subarray(0, n), forced) < 0) return -1;
      for (let x = 0; x < n; x++) {
        const f = forced[x];
        if (f < 0) continue;
        const p = base + x;
        if (grid[p] < 0) {
          grid[p] = f;
          if (!colDirty[x]) { colDirty[x] = 1; queue.push(H + x); }
        } else if (grid[p] !== f) {
          return -1;
        }
      }
    }
  }
  for (let i = 0; i < W * H; i++) if (grid[i] < 0) return 0;
  return 1;
}

// Order unknown cells by how constrained their lines are (fewest
// unknowns in the tighter of its row / column first), then row, col.
function unknownCells(grid, W, H) {
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] < 0) { rowU[y]++; colU[x]++; }
    }
  }
  const cells = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] < 0) cells.push([y, x, Math.min(rowU[y], colU[x])]);
    }
  }
  cells.sort((a, b) => (a[2] - b[2]) || (a[0] - b[0]) || (a[1] - b[1]));
  return cells;
}

// Full probing: for every unknown cell, try both values with propagation;
// a contradiction fixes the cell to the other value. Repeats until a
// whole pass makes no progress. Entry grid must already be propagated
// to a fixed point. Returns -1 contradiction, 1 solved, 0 done.
function probeAll(grid, W, H, rows, cols, work, globalWork) {
  const PROBE_LIMIT = 25000;
  for (;;) {
    const cells = unknownCells(grid, W, H);
    if (cells.length === 0) return 1;
    if (work && work.probes > PROBE_LIMIT) return 0;
    // Hard ceiling for the whole set, checked inside probing too so a
    // single phase cannot overshoot it by a whole pass.
    if (globalWork && globalWork.lines + (work ? work.lines : 0) > GLOBAL_LINE_BUDGET) return 0;
    let progress = false;
    for (let ci = 0; ci < cells.length; ci++) {
      const y = cells[ci][0];
      const x = cells[ci][1];
      const p = y * W + x;
      if (grid[p] >= 0) continue;
      let decided = false;
      for (let v = 1; v >= 0; v--) {
        if (work) work.probes++;
        const trial = grid.slice();
        trial[p] = v;
        const ts = propagate(trial, W, H, rows, cols, work, y, x);
        if (ts < 0) {
          grid[p] = 1 - v;
          const s2 = propagate(grid, W, H, rows, cols, work, y, x);
          if (s2 < 0) return -1;
          if (s2 === 1) return 1;
          progress = true;
          decided = true;
          break;
        }
        if (ts === 1) {
          grid.set(trial);
          return 1;
        }
      }
      if (decided) break;
    }
    if (!progress) return 0;
  }
}

// Pick the branching cell: first unknown cell of the line (row or
// column) with the fewest unknowns, ties broken by row then column.
function pickCell(grid, W, H) {
  let best = null;
  let bestU = 1e9;
  for (let y = 0; y < H; y++) {
    let u = 0;
    let firstX = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] < 0) { u++; if (firstX < 0) firstX = x; }
    }
    if (u > 0 && u < bestU) { bestU = u; best = [y, firstX]; }
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    let firstY = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] < 0) { u++; if (firstY < 0) firstY = y; }
    }
    if (u > 0 && u < bestU) { bestU = u; best = [firstY, x]; }
  }
  return best;
}

function dfs(grid, W, H, rows, cols, budget, work, seedY, seedX) {
  if (budget.exceeded) return null;
  budget.nodes++;
  if (budget.nodes > budget.limit) { budget.exceeded = true; return null; }
  let st;
  if (seedY === -2) {
    st = 0;
    for (let i = 0; i < W * H; i++) {
      if (grid[i] < 0) { st = 0; break; }
      if (i === W * H - 1) st = 1;
    }
  } else {
    st = propagate(grid, W, H, rows, cols, work, seedY, seedX);
  }
  if (st < 0) return null;
  if (st === 1) return grid;
  const cell = pickCell(grid, W, H);
  if (!cell) return grid;
  const p = cell[0] * W + cell[1];
  for (let v = 1; v >= 0; v--) {
    const trial = grid.slice();
    trial[p] = v;
    const res = dfs(trial, W, H, rows, cols, budget, work, cell[0], cell[1]);
    if (res) return res;
    if (budget.exceeded) return null;
  }
  return null;
}

// Total line solves allowed for the whole set: a hard, work-counted
// ceiling so a hard puzzle can never eat the 60 s wall for all ten.
const GLOBAL_LINE_BUDGET = 260000;

function solveOne(puz, globalWork) {
  const W = puz.W;
  const H = puz.H;
  const area = W * H;
  const grid = new Int8Array(W * H).fill(-1);
  const work = { lines: 0, probes: 0 };
  const noteLines = (n) => { globalWork.lines += n; };
  let st = propagate(grid, W, H, puz.rows, puz.cols, work);
  noteLines(work.lines);
  work.lines = 0;
  if (st === 1) return grid;
  if (st < 0) return grid;
  // Probing, capped: it is the workhorse for medium puzzles.
  if (globalWork.lines < GLOBAL_LINE_BUDGET) {
    st = probeAll(grid, W, H, puz.rows, puz.cols, work, globalWork);
    noteLines(work.lines);
    work.lines = 0;
    if (st === 1) return grid;
    if (st < 0) return grid;
  }
  const unknown = grid.filter((v) => v < 0).length;
  const budget = { nodes: 0, limit: 0, exceeded: false };
  if (unknown <= 400) {
    budget.limit = area < 1200 ? NODE_LIMIT_SMALL : area < 2500 ? NODE_LIMIT_MED : 4000;
    if (globalWork.lines < GLOBAL_LINE_BUDGET) {
      const res = dfs(grid, W, H, puz.rows, puz.cols, budget, work, -2, -2);
      noteLines(work.lines);
      work.lines = 0;
      if (res) return res;
    }
  } else if (globalWork.lines < GLOBAL_LINE_BUDGET) {
    // Wide-open puzzle: try row-placement search first, then a short
    // cell backtrack, both strictly budgeted.
    const res = rowDFS(puz, grid, area < 2500 ? 150 : 120, 25, work);
    noteLines(work.lines);
    work.lines = 0;
    if (res) return res;
    budget.limit = 1500;
    const res2 = dfs(grid, W, H, puz.rows, puz.cols, budget, work, -2, -2);
    noteLines(work.lines);
    work.lines = 0;
    if (res2) return res2;
  }
  // Unsolved within budget: fill the rest empty so the answer is at
  // least in the stated format (answered, 0 points) instead of missing.
  for (let i = 0; i < W * H; i++) if (grid[i] < 0) grid[i] = 0;
  return grid;
}

function main() {
  const ids = readdirSync(IN_DIR).sort();
  const puzzles = [];
  for (const id of ids) {
    let text;
    try {
      text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
    } catch {
      continue;
    }
    const puz = parsePuzzle(text);
    puzzles.push({ id, puz, area: puz.W * puz.H });
  }
  // Smallest first, so big puzzles keep the deterministic work budget.
  puzzles.sort((a, b) => (a.area - b.area) || (a.id < b.id ? -1 : 1));
  const globalWork = { lines: 0 };
  for (const item of puzzles) {
    const grid = solveOne(item.puz, globalWork);
    const lines = [];
    for (let y = 0; y < item.puz.H; y++) {
      let row = '';
      for (let x = 0; x < item.puz.W; x++) row += grid[y * item.puz.W + x] === 1 ? '#' : '.';
      lines.push(row);
    }
    mkdirSync(join(OUT_DIR, item.id), { recursive: true });
    writeFileSync(join(OUT_DIR, item.id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();

// ---- Row-placement search (fallback for puzzles probing leaves wide open) ----
// Per-cell costs from the number of remaining completions of each column
// (capped counts, least-constraining value first), then k-best row
// placements in increasing cost order, each tested by propagation.
const fwCnt = new Float64Array(81 * 256);
const bwCnt = new Float64Array(81 * 256);
const CAPC = 1000000;

// Count (capped) of clue-satisfying completions of a column with cell r = v,
// given known cells in pattern (-1 free). out = [count0, count1].
function colCountAt(pattern, clues, r, out) {
  const n = pattern.length;
  const st = lineSetup(clues);
  const S = st.S;
  for (let i = 0; i <= n; i++) { fwCnt.fill(0, i * S, (i + 1) * S); bwCnt.fill(0, i * S, (i + 1) * S); }
  fwCnt[st.start] = 1;
  for (let i = 0; i < n; i++) {
    const b = i * S, nb = (i + 1) * S, pv = pattern[i];
    for (let s = 0; s < S; s++) {
      const f = fwCnt[b + s];
      if (f === 0) continue;
      if (pv !== 1) { const d = st.t0[s]; if (d >= 0) fwCnt[nb + d] = Math.min(CAPC, fwCnt[nb + d] + f); }
      if (pv !== 0) { const d = st.t1[s]; if (d >= 0) fwCnt[nb + d] = Math.min(CAPC, fwCnt[nb + d] + f); }
    }
  }
  for (let s = 0; s < S; s++) bwCnt[n * S + s] = st.accept[s] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const b = i * S, nb = (i + 1) * S, pv = pattern[i];
    for (let s = 0; s < S; s++) {
      let tot = 0;
      if (pv !== 1) { const d = st.t0[s]; if (d >= 0) tot += bwCnt[nb + d]; }
      if (pv !== 0) { const d = st.t1[s]; if (d >= 0) tot += bwCnt[nb + d]; }
      bwCnt[b + s] = Math.min(CAPC, tot);
    }
  }
  let c0 = 0, c1 = 0;
  const fb = r * S, bb = (r + 1) * S;
  const pv = pattern[r];
  for (let s = 0; s < S; s++) {
    const f = fwCnt[fb + s];
    if (f === 0) continue;
    if (pv !== 1) { const d = st.t0[s]; if (d >= 0) c0 = Math.min(CAPC, c0 + f * bwCnt[bb + d]); }
    if (pv !== 0) { const d = st.t1[s]; if (d >= 0) c1 = Math.min(CAPC, c1 + f * bwCnt[bb + d]); }
  }
  out[0] = c0; out[1] = c1;
}

// k-best row placements in increasing per-cell-cost order. A best-first
// (A*) enumeration over the line DP: ties are broken depth-first so the
// heap stays small even when many placements share the same cost.
function kBestPlacements(clues, c0, c1, known, W, K) {
  const st = lineSetup(clues);
  const S = st.S;
  const INF = 1000000000;
  const bwd = new Int32Array((W + 1) * S).fill(INF);
  for (let s = 0; s < S; s++) bwd[W * S + s] = st.accept[s] ? 0 : INF;
  for (let i = W - 1; i >= 0; i--) {
    const b = i * S, nb = (i + 1) * S, kv = known[i];
    for (let s = 0; s < S; s++) {
      let best = INF;
      if (kv !== 1) { const d = st.t0[s]; if (d >= 0 && bwd[nb + d] < INF) { const c = c0[i] + bwd[nb + d]; if (c < best) best = c; } }
      if (kv !== 0) { const d = st.t1[s]; if (d >= 0 && bwd[nb + d] < INF) { const c = c1[i] + bwd[nb + d]; if (c < best) best = c; } }
      bwd[b + s] = best;
    }
  }
  const heap = [];
  let seq = 0;
  function better(a, b) {
    if (a.pri !== b.pri) return a.pri < b.pri;
    if (a.i !== b.i) return a.i > b.i;
    return a.seq < b.seq;
  }
  function hpush(e) {
    heap.push(e);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (better(heap[p], heap[i])) break;
      const t = heap[p]; heap[p] = heap[i]; heap[i] = t; i = p;
    }
  }
  function hpop() {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1, r = l + 1;
        let m = i;
        if (l < heap.length && better(heap[l], heap[m])) m = l;
        if (r < heap.length && better(heap[r], heap[m])) m = r;
        if (m === i) break;
        const t = heap[m]; heap[m] = heap[i]; heap[i] = t; i = m;
      }
    }
    return top;
  }
  if (bwd[st.start] >= INF) return [];
  hpush({ pri: bwd[st.start], seq: seq++, i: 0, s: st.start, cost: 0, path: '' });
  const out = [];
  while (heap.length > 0 && out.length < K) {
    const e = hpop();
    if (e.i === W) {
      if (st.accept[e.s]) {
        const arr = new Int8Array(W);
        for (let k = 0; k < W; k++) arr[k] = e.path.charCodeAt(k) - 48;
        out.push(arr);
      }
      continue;
    }
    const kv = known[e.i];
    const nb = (e.i + 1) * S;
    if (kv !== 1) {
      const d = st.t0[e.s];
      if (d >= 0 && bwd[nb + d] < INF) hpush({ pri: e.cost + c0[e.i] + bwd[nb + d], seq: seq++, i: e.i + 1, s: d, cost: e.cost + c0[e.i], path: e.path + '0' });
    }
    if (kv !== 0) {
      const d = st.t1[e.s];
      if (d >= 0 && bwd[nb + d] < INF) hpush({ pri: e.cost + c1[e.i] + bwd[nb + d], seq: seq++, i: e.i + 1, s: d, cost: e.cost + c1[e.i], path: e.path + '1' });
    }
  }
  return out;
}

function verifyGrid(grid, puz) {
  const W = puz.W, H = puz.H;
  const clueOf = (cells) => { const o = []; let r = 0; for (const c of cells) { if (c === 1) r++; else if (r) { o.push(r); r = 0; } } if (r) o.push(r); return o; };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) { const row = []; for (let x = 0; x < W; x++) row.push(grid[y * W + x]); if (!same(clueOf(row), puz.rows[y])) return false; }
  for (let x = 0; x < W; x++) { const col = []; for (let y = 0; y < H; y++) col.push(grid[y * W + x]); if (!same(clueOf(col), puz.cols[x])) return false; }
  return true;
}

// Depth-first search over whole rows: branch on the first incomplete row,
// trying its k-best placements (ordered by remaining column completions),
// propagating after each placement. `budget` caps row-nodes.
// `start` is a grid already propagated to a fixed point.
function rowDFS(puz, start, maxNodes, K, work) {
  const W = puz.W, H = puz.H;
  const nodes = { n: 0 };
  const grid0 = start;
  const c0 = new Int32Array(W), c1 = new Int32Array(W);
  const pattern = new Int8Array(H);
  const costPair = [0, 0];
  const known = new Int8Array(W);
  const LOGC = Math.log(CAPC + 1);
  function rec(grid) {
    nodes.n++;
    if (nodes.n > maxNodes) return null;
    let r = -1;
    for (let y = 0; y < H; y++) {
      let unk = false;
      for (let x = 0; x < W; x++) if (grid[y * W + x] < 0) { unk = true; break; }
      if (unk) { r = y; break; }
    }
    if (r < 0) return verifyGrid(grid, puz) ? grid : null;
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) pattern[y] = grid[y * W + x];
      colCountAt(pattern, puz.cols[x], r, costPair);
      c0[x] = costPair[0] === 0 ? 1000000000 : Math.round(1000 * (LOGC - Math.log(costPair[0] + 1)) / LOGC);
      c1[x] = costPair[1] === 0 ? 1000000000 : Math.round(1000 * (LOGC - Math.log(costPair[1] + 1)) / LOGC);
    }
    for (let x = 0; x < W; x++) known[x] = grid[r * W + x];
    const placements = kBestPlacements(puz.rows[r], c0, c1, known, W, K);
    for (const pl of placements) {
      const trial = grid.slice();
      for (let x = 0; x < W; x++) trial[r * W + x] = pl[x];
      const st = propagate(trial, W, H, puz.rows, puz.cols, work, r, -1);
      if (st < 0) continue;
      if (st === 1) return trial;
      const res = rec(trial);
      if (res) return res;
      if (nodes.n > maxNodes) return null;
    }
    return null;
  }
  return rec(grid0);
}
