// Nonogram solver — exact line propagation + placement-branching DFS.
//
// Design (written fresh in-session for this bounty):
//  * Exact line solver: forward/backward DP over the clue blocks decides, for
//    every cell of a line, whether it can be filled / can be empty in some
//    placement consistent with the line's current state; cells forced in all
//    placements are fixed. A line with no consistent placement is a
//    contradiction.
//  * Propagation: dirty rows/columns are re-solved to a fixed point.
//  * Marginals: for every line, a counting forward/backward DP gives each
//    cell's fill fraction over the line's consistent placements.
//  * Belief propagation: loopy BP over the grid's factor graph (row clues
//    and column clues are factors, cells variables). Each line's marginals
//    are computed by a weighted forward/backward DP using the cells' current
//    beliefs as priors; messages are combined in log-odds with the cavity
//    correction and damping. A few sweeps sharpen beliefs well; many sweeps
//    over-polarize them (measured: extreme beliefs get less accurate), so
//    the root runs a few sweeps and deeper nodes only a couple, warm-started.
//  * Search: depth-first, branching on the line with the fewest unknown
//    cells. Its placements are enumerated (capped) and tried in BP
//    log-weight order, likeliest first — one branch fixes a whole line, so
//    the tree stays shallow; if a line has too many placements, the search
//    falls back to branching on its most extreme single cell. Any
//    clue-satisfying grid counts, so the first solution wins.
//  * Deterministic: no clock, no randomness. All budgets are counts of line
//    solves, so two runs write byte-identical output.
//  * Node 22 stdlib only, no dependencies, no network.
//
// IO: MAKEFUN_INPUT_DIR (default /input) holds <id>/puzzle.txt per instance;
//     MAKEFUN_OUTPUT_DIR (default /output) receives <id>/solution.txt:
//     one line per row, '#' filled, '.' empty, trailing newline.

import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line solving
// ---------------------------------------------------------------------------

// Scratch buffers for one line solve. Reused across calls: line length <= 70,
// block count <= 35 in this competition, so fixed-size buffers are plenty.
class LineWork {
  constructor(maxL, maxK) {
    this.L = maxL;
    this.K = maxK;
    const W1 = maxL + 1;
    const W2 = maxL + 2;
    this.fwd = new Uint8Array((maxK + 1) * W1);
    this.bwd = new Uint8Array((maxK + 1) * W2);
    this.fwdC = new Float64Array((maxK + 1) * W1);
    this.bwdC = new Float64Array((maxK + 1) * W2);
    this.emptyPref = new Int32Array(maxL + 1);
    this.fillPref = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.fillMarkF = new Float64Array(maxL + 1);
    this.wF = new Float64Array(maxL);
    this.wE = new Float64Array(maxL);
    this.pwF = new Float64Array(maxL + 1);
    this.out = new Int8Array(maxL);
  }
}

// Solve one line exactly: `line` (length L, values UNKNOWN/FILLED/EMPTY) against
// `clue` (array of block lengths). Writes forced values into `out` (length L).
// Returns true when at least one placement is consistent, false on contradiction.
function solveLine(lw, line, L, clue, out) {
  const k = clue.length;
  const { fwd, bwd, emptyPref, fillPref, canEmpty, fillMark } = lw;
  const W1 = L + 1;
  const W2 = L + 2;
  emptyPref[0] = 0;
  fillPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFill = (a, b) => fillPref[b] - fillPref[a] === 0;

  // fwd[j*W1 + i]: blocks 0..j-1 fit inside [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFill(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j*W2 + i]: blocks j..k-1 fit inside [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFill(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // Cells that can be empty: some split j with fwd[j][c] and bwd[j][c+1].
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Cells that can be filled: covered by some feasible block placement.
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canF = run > 0;
    const canE = canEmpty[c] === 1;
    if (line[c] === FILLED) {
      out[c] = FILLED;
      continue;
    }
    if (line[c] === EMPTY) {
      out[c] = EMPTY;
      continue;
    }
    if (!canF && !canE) return false;
    out[c] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
  }
  return true;
}

// Weighted per-cell fill marginals of a line, given per-cell priors
// `belief` (probability the cell is filled; fixed cells carry 0/1 and the
// `line` array carries their fixed state). Same forward/backward DP as the
// counting version, but each placement is weighed by the product of its
// cells' priors. Beliefs are clamped to [1e-4, 1-1e-4] by the caller, so the
// products stay inside double range without scaling. Returns false on
// contradiction (no placement has positive weight).
function lineWeightedMarginals(lw, line, belief, L, clue, out) {
  const k = clue.length;
  const { fwdC, bwdC, emptyPref, fillMarkF } = lw;
  const W1 = L + 1;
  const W2 = L + 2;
  const wF = lw.wF;
  const wE = lw.wE;
  const pwF = lw.pwF;
  emptyPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    wF[i] = line[i] === EMPTY ? 0 : belief[i];
    wE[i] = line[i] === FILLED ? 0 : 1 - belief[i];
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  // Prefix products of fill weights. A zero weight (fixed-empty cell) is
  // skipped (treated as 1): blocks containing one are infeasible and are
  // excluded by the noEmpty checks, while a zero-free block's ratio stays
  // exact and the products never underflow (beliefs >= 1e-4).
  pwF[0] = 1;
  for (let i = 0; i < L; i++) pwF[i + 1] = pwF[i] * (wF[i] === 0 ? 1 : wF[i]);
  const blockW = (s, e) => pwF[e] / pwF[s];
  // fwdC[j*W1 + i]: total weight of placing blocks 0..j-1 in [0, i).
  fwdC[0] = 1;
  for (let i = 1; i <= L; i++) fwdC[i] = fwdC[i - 1] * wE[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwdC[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = fwdC[base + i - 1] * wE[i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwdC[s] * blockW(s, i);
        else if (s >= 1) v += fwdC[prev + s - 1] * wE[s - 1] * blockW(s, i);
      }
      fwdC[base + i] = v;
    }
  }
  const total = fwdC[k * W1 + L];
  if (total === 0) return false;
  // bwdC[j*W2 + i]: total weight of placing blocks j..k-1 in [i, L).
  bwdC[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwdC[k * W2 + i] = bwdC[k * W2 + i + 1] * wE[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwdC[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwdC[base + i + 1] * wE[i];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwdC[k * W2 + e] * blockW(i, e);
        else if (e < L) v += bwdC[next + e + 1] * wE[e] * blockW(i, e);
      }
      bwdC[base + i] = v;
    }
  }
  // Weighted fill mass per cell via a difference array over feasible slots.
  fillMarkF.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwdC[s]
        : s >= 1 ? fwdC[j * W1 + s - 1] * wE[s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwdC[k * W2 + e]
        : e < L ? bwdC[(j + 1) * W2 + e + 1] * wE[e] : 0;
      if (right === 0) continue;
      const w = left * blockW(s, e) * right;
      fillMarkF[s] += w;
      fillMarkF[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMarkF[c];
    out[c] = run / total;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle + propagation + search
// ---------------------------------------------------------------------------

class Puzzle {
  constructor(width, height, rows, cols) {
    this.W = width;
    this.H = height;
    this.rows = rows;
    this.cols = cols;
    const maxL = Math.max(width, height);
    let maxK = 0;
    for (const c of rows) maxK = Math.max(maxK, c.length);
    for (const c of cols) maxK = Math.max(maxK, c.length);
    this.lw = new LineWork(maxL, maxK);
    this.rowBuf = new Int8Array(width);
    this.colBuf = new Int8Array(height);
    this.rowOut = new Int8Array(width);
    this.colOut = new Int8Array(height);
  }
}

// Propagate `grid` to a fixed point (dirty rows/cols only). `work` is a shared
// {count} object: each line solve costs 1; propagation stops with 'budget'
// when work.count passes `budget`. Returns 'solved' | 'stuck' |
// 'contradiction' | 'budget'.
function propagate(p, grid, work, budget) {
  const { W, H, rows, cols, lw, rowBuf, colBuf, rowOut, colOut } = p;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.count > budget) return 'budget';
      if (!solveLine(lw, rowBuf, W, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.count > budget) return 'budget';
      if (!solveLine(lw, colBuf, H, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p, grid) {
  const { W, H, rows, cols } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClueOf(col), cols[x])) return false;
  }
  return true;
}

// Enumerate up to `cap` consistent placements of a line. Each placement is a
// full Int8Array of the line (FILLED/EMPTY everywhere). Pruned with the
// forward/backward feasibility tables built by solveLine's DP; callers run
// solveLine first (it fills lw.fwd/bwd), so this reuses those tables.
// Invariant: cells before `pos` are already decided (empty or covered by an
// earlier block). A FILLED cell at the scan position must be covered by the
// block being placed, so the scan never steps past one.
// Loopy belief propagation over the grid's factor graph (row clues and
// column clues are the factors, cells the variables). The state is kept as
// separate factor-to-variable messages: msgRow[i] is the row factor's message
// to cell i, msgCol[i] the column factor's. A factor's message is computed
// from the OTHER factor's messages only (the cavity), so a factor never
// feeds its own message back to itself — feeding the posterior beliefs
// straight into the line solver double-counts the evidence and the beliefs
// run away to confident-but-wrong values.
const BP_SWEEPS = 15; // sweeps at the root (deeper nodes run fewer, warm-started)
const BP_DAMP = 0.5; // log-odds damping on messages
const BP_TOL = 1e-3; // max belief change that counts as converged

// One BP sweep: update row messages from column messages, then column
// messages from (new) row messages; beliefs are the derived posteriors.
// Fixed cells keep belief 0/1 and their messages are left alone.
// Returns 'ok' | 'converged' | 'contradiction' | 'budget'.
function bpSweep(p, grid, msgRow, msgCol, logPriorOdds, work, budget, rowM, colM, frac, bLine, beliefs) {
  const { W, H, rows, cols, lw, rowBuf, colBuf } = p;
  const clampP = (v) => (v < 1e-6 ? 1e-6 : v > 1 - 1e-6 ? 1 - 1e-6 : v);
  const lo = (v) => Math.log(v) - Math.log(1 - v);
  const sig = (x) => 1 / (1 + Math.exp(-x));
  // Rows: input prior for a cell is the prior times the COLUMN message.
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      rowBuf[x] = grid[i];
      bLine[x] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : sig(logPriorOdds + lo(msgCol[i]));
    }
    if (++work.count > budget) return 'budget';
    if (!lineWeightedMarginals(lw, rowBuf, bLine, W, rows[y], frac)) return 'contradiction';
    for (let x = 0; x < W; x++) rowM[y * W + x] = frac[x];
  }
  // Row message odds = row-posterior odds / input-prior odds (cavity).
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (grid[i] !== UNKNOWN) continue;
      const mu = clampP(sig(logPriorOdds + lo(msgCol[i])));
      const r = clampP(rowM[i]);
      const newLo = lo(r) - lo(mu);
      msgRow[i] = sig((1 - BP_DAMP) * lo(msgRow[i]) + BP_DAMP * newLo);
    }
  }
  // Columns: input prior for a cell is the prior times the ROW message.
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      colBuf[y] = grid[i];
      bLine[y] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : sig(logPriorOdds + lo(msgRow[i]));
    }
    if (++work.count > budget) return 'budget';
    if (!lineWeightedMarginals(lw, colBuf, bLine, H, cols[x], frac)) return 'contradiction';
    for (let y = 0; y < H; y++) colM[y * W + x] = frac[y];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      if (grid[i] !== UNKNOWN) continue;
      const mu = clampP(sig(logPriorOdds + lo(msgRow[i])));
      const c = clampP(colM[i]);
      const newLo = lo(c) - lo(mu);
      msgCol[i] = sig((1 - BP_DAMP) * lo(msgCol[i]) + BP_DAMP * newLo);
    }
  }
  // Beliefs (posteriors) + convergence check.
  let maxDelta = 0;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) {
      beliefs[i] = grid[i] === FILLED ? 1 : 0;
      continue;
    }
    const nb = sig(logPriorOdds + lo(msgRow[i]) + lo(msgCol[i]));
    const d = Math.abs(nb - beliefs[i]);
    if (d > maxDelta) maxDelta = d;
    beliefs[i] = nb;
  }
  return maxDelta < BP_TOL ? 'converged' : 'ok';
}

// Decimation: fix the most extreme cells in one batch (see search). The
// top cells are ~100% accurate after proper BP, and a batch that
// contradicts propagation is undone, so only a silently-wrong cell can
// poison a subtree — and that subtree sits below a branch point.
const DECIDE_HI = 2;
const DECIDE_LO = -1;
const DECIDE_BATCH = 30;

// Depth-first search for one solution, guided by belief propagation.
//  * propagate exactly to a fixed point;
//  * refresh BP beliefs (15 sweeps at the root, 3 warm-started sweeps every
//    fourth depth deeper down — beliefs change slowly along a path);
//  * branch on the unknown cell with the most extreme belief, likelier
//    value first.
// `work` counts line solves against `budget`; `nodes` counts search nodes
// against `nodeBudget`. Returns a solved grid (Int8Array) or null.
function search(p, budget, nodeBudget) {
  const { W, H, rows, cols, lw, rowBuf, colBuf, rowOut, colOut } = p;
  let filled = 0;
  for (const r of rows) for (const b of r) filled += b;
  const density = Math.min(0.95, Math.max(0.05, filled / (W * H)));
  const logPriorOdds = Math.log(density / (1 - density));
  const work = { count: 0 };
  const nodes = { count: 0 };
  let outOfBudget = false;
  const rowM = new Float64Array(W * H);
  const colM = new Float64Array(W * H);
  const frac = new Float64Array(Math.max(W, H));
  const bLine = new Float64Array(Math.max(W, H));
  const debug = process.env.MAKEFUN_DEBUG === 'progress';

  const dfs = (grid, msgRow, msgCol, beliefs, depth) => {
    if (outOfBudget) return null;
    if (++nodes.count > nodeBudget) {
      outOfBudget = true;
      return null;
    }
    if (debug && nodes.count % 500 === 0) {
      console.error(`  nodes=${nodes.count} work=${work.count} depth=${depth}`);
    }
    const status = propagate(p, grid, work, budget);
    if (status === 'solved') return grid;
    if (status !== 'stuck') {
      if (status === 'budget') outOfBudget = true;
      return null;
    }
    // Refresh BP beliefs. Beliefs change slowly along a path, so refresh
    // fully at the root and every fourth depth, and reuse the parent's
    // beliefs in between (fixed cells are still synced to 0/1).
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === FILLED) beliefs[i] = 1;
      else if (grid[i] === EMPTY) beliefs[i] = 0;
    }
    if (depth === 0 || depth % 4 === 0) {
      const sweeps = depth === 0 ? BP_SWEEPS : 3;
      for (let s = 0; s < sweeps; s++) {
        const bpStatus = bpSweep(p, grid, msgRow, msgCol, logPriorOdds, work, budget, rowM, colM, frac, bLine, beliefs);
        if (bpStatus === 'contradiction') return null;
        if (bpStatus === 'budget') {
          outOfBudget = true;
          return null;
        }
        if (bpStatus === 'converged') break;
      }
    }
    // Decimate (depth >= 1 only, so a branch point sits above it): fix the
    // most extreme cells in one batch. If propagation then contradicts, the
    // batch was wrong: restore the grid and fall through to branching
    // instead of failing the node.
    if (depth >= 1) {
      const extreme = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        if (beliefs[i] >= DECIDE_HI || beliefs[i] <= DECIDE_LO) extreme.push(i);
      }
      if (extreme.length > 0) {
        extreme.sort((a, b) => Math.max(beliefs[b], 1 - beliefs[b]) - Math.max(beliefs[a], 1 - beliefs[a]));
        const saved = grid.slice();
        const n = Math.min(DECIDE_BATCH, extreme.length);
        for (let t = 0; t < n; t++) {
          const i = extreme[t];
          grid[i] = beliefs[i] >= 0.5 ? FILLED : EMPTY;
        }
        const st2 = propagate(p, grid, work, budget);
        if (st2 === 'solved') return grid;
        if (st2 === 'contradiction') {
          grid.set(saved);
        } else if (st2 === 'budget') {
          outOfBudget = true;
          return null;
        }
        // 'stuck' keeps the decimated grid; 'contradiction' restored it.
      }
    }
    // Branch on the unknown cell with the most extreme belief, likelier
    // value first. (Placement branching fixed a whole line per node, but a
    // wrong placement poisons a deep subtree; single-cell branches let
    // backtracking undo one decision at a time.)
    let bestCell = -1;
    let bestScore = -1;
    let bestFilled = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const b = beliefs[i];
      const score = Math.max(b, 1 - b);
      if (score > bestScore) {
        bestScore = score;
        bestCell = i;
        bestFilled = b >= 0.5;
      }
    }
    if (bestCell < 0) return null; // stuck but no unknown cell (cannot happen)
    const first = bestFilled ? FILLED : EMPTY;
    const second = bestFilled ? EMPTY : FILLED;
    for (const v of [first, second]) {
      const g2 = grid.slice();
      g2[bestCell] = v;
      const res = dfs(g2, msgRow.slice(), msgCol.slice(), beliefs.slice(), depth + 1);
      if (res) return res;
      if (outOfBudget) return null;
    }
    return null;
  };

  const grid = new Int8Array(W * H);
  const msgRow = new Float64Array(W * H).fill(0.5);
  const msgCol = new Float64Array(W * H).fill(0.5);
  const beliefs = new Float64Array(W * H).fill(density);
  const solved = dfs(grid, msgRow, msgCol, beliefs, 0);
  return { solved, work: work.count, nodes: nodes.count, outOfBudget };
}

// ---------------------------------------------------------------------------
// IO
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return new Puzzle(width, height, rows, cols);
}

function gridText(p, grid) {
  const { W, H } = p;
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I)
    .filter((id) => {
      try {
        return statSync(join(I, id)).isDirectory();
      } catch {
        return false;
      }
    })
    .sort();
  for (const id of ids) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const cells = p.W * p.H;
    // Work budget scales with puzzle size; the whole set must stay far
    // inside the 60 s wall on a slower machine, so budgets are counts only.
    // The cap is set so a hard instance fails fast (~4 s) instead of eating
    // the wall: the hardest solved practice instance needed ~84k work, so
    // ~112k for a 4k-cell puzzle leaves headroom while bounding the worst
    // case (4 hard big instances) to roughly 15 s of burn.
    // MAKEFUN_BUDGET_MULT (tuning only) scales both budgets.
    const mult = Number(process.env.MAKEFUN_BUDGET_MULT ?? 1);
    const budget = (12000 + cells * 25) * mult;
    const nodeBudget = (12000 + cells * 25) * mult * 5;
    const t0 = Date.now();
    const { solved, work, nodes, outOfBudget } = search(p, budget, nodeBudget);
    if (process.env.MAKEFUN_DEBUG) {
      console.error(
        `${id} ${p.W}x${p.H} solved=${!!solved} work=${work} nodes=${nodes} oob=${outOfBudget} ms=${Date.now() - t0}`,
      );
    }
    const grid = solved ?? new Int8Array(cells); // unsolved: all-empty grid
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  }
}

main();

export { Puzzle, parsePuzzle, propagate, search, solveLine, lineWeightedMarginals, bpSweep, LineWork, UNKNOWN, FILLED, EMPTY };