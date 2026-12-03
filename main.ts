// Nonogram solver: exact line solving by dynamic programming, constraint
// propagation, probing (failed-literal and consensus deductions), and
// backtracking search that branches on the completions of the most
// constrained line. Work is budgeted by counted line solves, never by the
// clock, so two executions on the same set write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Global work budget, counted in line solves across the whole set.
let workLeft = 40000000;
// Per-puzzle search-node budget.
const NODE_BUDGET = 8000;
// Completion counts are capped here when ranking lines for branching.
const COUNT_CAP = 1e18;
// Branch on a line's completions directly when it has at most this many.
const LINE_BRANCH_MAX = 24;

const MAXN = 128;
const MAXK = 64;
const STRIDE = MAXK + 1;
const fwd = new Uint8Array((MAXN + 1) * STRIDE);
const bwd = new Uint8Array((MAXN + 1) * STRIDE);
const canFill = new Uint8Array(MAXN);
const canEmpty = new Uint8Array(MAXN);
const emptyPref = new Int32Array(MAXN + 1);
const diffFill = new Int32Array(MAXN + 1);
const dedIdx = new Int32Array(MAXN);
const dedVal = new Int32Array(MAXN);
const cnt = new Float64Array((MAXN + 1) * STRIDE);

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function canPlace(cells, s, len) {
  const n = cells.length;
  return (
    s + len <= n &&
    emptyPref[s + len] - emptyPref[s] === 0 &&
    (s + len === n || cells[s + len] !== FILLED)
  );
}

// Forward/backward reachability for one line. Returns false on contradiction.
function lineDP(cells, clue) {
  const n = cells.length;
  const k = clue.length;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  fwd.fill(0, 0, (n + 1) * STRIDE);
  bwd.fill(0, 0, (n + 1) * STRIDE);
  fwd[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (!fwd[i * STRIDE + j]) continue;
      if (i < n && cells[i] !== FILLED) fwd[(i + 1) * STRIDE + j] = 1;
      if (j < k && canPlace(cells, i, clue[j])) {
        const e = i + clue[j];
        fwd[(e + (e < n ? 1 : 0)) * STRIDE + j + 1] = 1;
      }
    }
  }
  if (!fwd[n * STRIDE + k]) return false;
  bwd[n * STRIDE + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      let ok = 0;
      if (i < n && cells[i] !== FILLED && bwd[(i + 1) * STRIDE + j]) ok = 1;
      if (!ok && j < k && canPlace(cells, i, clue[j])) {
        const e = i + clue[j];
        if (bwd[(e + (e < n ? 1 : 0)) * STRIDE + j + 1]) ok = 1;
      }
      bwd[i * STRIDE + j] = ok;
    }
  }
  return true;
}

// Deductions for one line: fills dedIdx/dedVal, returns their count,
// or -1 on contradiction.
function solveLine(cells, clue) {
  const n = cells.length;
  const k = clue.length;
  // Fast path: a fully decided line only needs its runs checked.
  let hasUnknown = false;
  for (let i = 0; i < n; i++) {
    if (cells[i] === UNKNOWN) {
      hasUnknown = true;
      break;
    }
  }
  if (!hasUnknown) {
    let j = 0;
    let run = 0;
    for (let i = 0; i <= n; i++) {
      if (i < n && cells[i] === FILLED) {
        run++;
      } else if (run > 0) {
        if (j >= k || clue[j] !== run) return -1;
        j++;
        run = 0;
      }
    }
    return j === k ? 0 : -1;
  }
  if (!lineDP(cells, clue)) return -1;
  canFill.fill(0, 0, n);
  canEmpty.fill(0, 0, n);
  diffFill.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!fwd[s * STRIDE + j] || !canPlace(cells, s, len)) continue;
      const e = s + len;
      if (!bwd[(e + (e < n ? 1 : 0)) * STRIDE + j + 1]) continue;
      diffFill[s]++;
      diffFill[e]--;
      if (e < n) canEmpty[e] = 1;
    }
  }
  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += diffFill[i];
    if (cover > 0) canFill[i] = 1;
  }
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[i * STRIDE + j] && bwd[(i + 1) * STRIDE + j]) {
        canEmpty[i] = 1;
        break;
      }
    }
  }
  let m = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    if (canFill[i] && !canEmpty[i]) {
      dedIdx[m] = i;
      dedVal[m] = FILLED;
      m++;
    } else if (canEmpty[i] && !canFill[i]) {
      dedIdx[m] = i;
      dedVal[m] = EMPTY;
      m++;
    } else if (!canFill[i] && !canEmpty[i]) {
      return -1;
    }
  }
  return m;
}

// Number of completions of one line, capped at COUNT_CAP; -1 on contradiction.
function countCompletions(cells, clue) {
  const n = cells.length;
  const k = clue.length;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  cnt.fill(0, 0, (n + 1) * STRIDE);
  cnt[n * STRIDE + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      let total = 0;
      if (i < n && cells[i] !== FILLED) total += cnt[(i + 1) * STRIDE + j];
      if (j < k && canPlace(cells, i, clue[j])) {
        const e = i + clue[j];
        total += cnt[(e + (e < n ? 1 : 0)) * STRIDE + j + 1];
      }
      cnt[i * STRIDE + j] = total > COUNT_CAP ? COUNT_CAP : total;
    }
  }
  const total = cnt[0];
  return total === 0 ? -1 : total;
}

// Collect up to cap completions of one line as full assignment arrays.
// Collection finishes before any branching, so propagation during the
// search cannot disturb the enumeration state.
function collectCompletions(cells, clue, cap) {
  const n = cells.length;
  const k = clue.length;
  const out = [];
  if (!lineDP(cells, clue)) return out;
  const assign = new Int8Array(n);
  const walk = (i, j) => {
    if (out.length >= cap) return;
    if (i === n) {
      if (j === k) out.push(Int8Array.from(assign));
      return;
    }
    // Place block j at i.
    if (j < k && canPlace(cells, i, clue[j])) {
      const e = i + clue[j];
      const nxt = e + (e < n ? 1 : 0);
      if (bwd[nxt * STRIDE + j + 1]) {
        for (let t = i; t < e; t++) assign[t] = FILLED;
        if (e < n) assign[e] = EMPTY;
        walk(nxt, j + 1);
      }
    }
    // Leave cell i empty.
    if (cells[i] !== FILLED && bwd[(i + 1) * STRIDE + j]) {
      assign[i] = EMPTY;
      walk(i + 1, j);
    }
  };
  walk(0, 0);
  return out;
}

const fillFrac = new Float64Array(MAXN);
const fwdCnt = new Float64Array((MAXN + 1) * STRIDE);

// For one line, fillFrac[i] becomes the share of its completions that fill
// cell i. Returns the completion count, or -1 on contradiction.
function lineMarginals(cells, clue) {
  const n = cells.length;
  const k = clue.length;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  fwdCnt.fill(0, 0, (n + 1) * STRIDE);
  cnt.fill(0, 0, (n + 1) * STRIDE);
  fwdCnt[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const v = fwdCnt[i * STRIDE + j];
      if (!v) continue;
      if (i < n && cells[i] !== FILLED) fwdCnt[(i + 1) * STRIDE + j] += v;
      if (j < k && canPlace(cells, i, clue[j])) {
        const e = i + clue[j];
        fwdCnt[(e + (e < n ? 1 : 0)) * STRIDE + j + 1] += v;
      }
    }
  }
  const total = fwdCnt[n * STRIDE + k];
  if (!total) return -1;
  cnt[n * STRIDE + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      let t = 0;
      if (i < n && cells[i] !== FILLED) t += cnt[(i + 1) * STRIDE + j];
      if (j < k && canPlace(cells, i, clue[j])) {
        const e = i + clue[j];
        t += cnt[(e + (e < n ? 1 : 0)) * STRIDE + j + 1];
      }
      cnt[i * STRIDE + j] = t;
    }
  }
  fillFrac.fill(0, 0, n);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!canPlace(cells, s, len)) continue;
      const e = s + len;
      const ways = fwdCnt[s * STRIDE + j] * cnt[(e + (e < n ? 1 : 0)) * STRIDE + j + 1];
      if (!ways) continue;
      for (let t = s; t < e; t++) fillFrac[t] += ways / total;
    }
  }
  return total;
}

const lineCells = new Int8Array(MAXN);

function readLine(grid, puzzle, line) {
  const { width, height } = puzzle;
  const isRow = line < height;
  const idx = isRow ? line : line - height;
  const n = isRow ? width : height;
  for (let t = 0; t < n; t++) {
    lineCells[t] = isRow ? grid[idx * width + t] : grid[t * width + idx];
  }
  return { isRow, idx, n, cells: lineCells.subarray(0, n) };
}

function cellOf(puzzle, isRow, idx, t) {
  return isRow ? idx * puzzle.width + t : t * puzzle.width + idx;
}

// Propagate line deductions until a fixed point. Mutates grid.
// Returns false on contradiction or when the work budget runs out.
function propagate(grid, puzzle, seedLines) {
  const { width, height, rows, cols } = puzzle;
  const inQueue = new Uint8Array(height + width);
  const queue = [];
  for (const l of seedLines) {
    if (!inQueue[l]) {
      inQueue[l] = 1;
      queue.push(l);
    }
  }
  while (queue.length > 0) {
    const line = queue.pop();
    inQueue[line] = 0;
    if (workLeft-- <= 0) return false;
    const { isRow, idx, cells } = readLine(grid, puzzle, line);
    const m = solveLine(cells, isRow ? rows[idx] : cols[idx]);
    if (m < 0) return false;
    for (let d = 0; d < m; d++) {
      const t = dedIdx[d];
      const v = dedVal[d];
      const cell = cellOf(puzzle, isRow, idx, t);
      if (grid[cell] === UNKNOWN) {
        grid[cell] = v;
        const cross = isRow ? height + t : t;
        if (!inQueue[cross]) {
          inQueue[cross] = 1;
          queue.push(cross);
        }
      } else if (grid[cell] !== v) {
        return false;
      }
    }
  }
  return true;
}

function allLines(puzzle) {
  const lines = [];
  for (let i = 0; i < puzzle.height + puzzle.width; i++) lines.push(i);
  return lines;
}

function countUnknown(grid) {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
  return c;
}

// One probing round: for candidate unknown cells, try both values with
// propagation. A value that contradicts fixes the other; deductions common
// to both branches are applied. Returns false on contradiction.
function probeRound(grid, puzzle, candidates, budget) {
  const { width, height } = puzzle;
  let changed = false;
  for (const cell of candidates) {
    if (grid[cell] !== UNKNOWN) continue;
    if (workLeft <= budget.workFloor) return true;
    const y = Math.floor(cell / width);
    const x = cell % width;
    const gF = Int8Array.from(grid);
    gF[cell] = FILLED;
    const okF = propagate(gF, puzzle, [y, height + x]);
    if (!okF && workLeft > budget.workFloor) {
      grid[cell] = EMPTY;
      changed = true;
      continue;
    }
    const gE = Int8Array.from(grid);
    gE[cell] = EMPTY;
    const okE = propagate(gE, puzzle, [y, height + x]);
    if (!okE && workLeft > budget.workFloor) {
      grid[cell] = FILLED;
      changed = true;
      continue;
    }
    if (okF && okE) {
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
          grid[i] = gF[i];
          changed = true;
        }
      }
    }
  }
  if (changed) return propagate(grid, puzzle, allLines(puzzle));
  return true;
}

// Candidate cells for probing: unknowns in lines with few unknowns left,
// most constrained first, capped deterministically.
function probeCandidates(grid, puzzle, cap) {
  const { width, height } = puzzle;
  const rowU = new Int32Array(height);
  const colU = new Int32Array(width);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] === UNKNOWN) {
        rowU[y]++;
        colU[x]++;
      }
    }
  }
  const scored = [];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] !== UNKNOWN) continue;
      scored.push([(rowU[y] + colU[x]) * 4096 + rowU[y] * colU[x], y * width + x]);
    }
  }
  scored.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return scored.slice(0, cap).map((s) => s[1]);
}

// The most constrained line: fewest unknowns, completion count breaking
// ties among the lines that share that minimum. Returns [line, count],
// [-1, 0] when every line is decided, [-2, 0] on contradiction.
function bestLine(grid, puzzle) {
  const { width, height, rows, cols } = puzzle;
  let minUnknowns = Infinity;
  const tied = [];
  for (let line = 0; line < height + width; line++) {
    const { cells } = readLine(grid, puzzle, line);
    let unknowns = 0;
    for (let t = 0; t < cells.length; t++) if (cells[t] === UNKNOWN) unknowns++;
    if (unknowns === 0) continue;
    if (unknowns < minUnknowns) {
      minUnknowns = unknowns;
      tied.length = 0;
      tied.push(line);
    } else if (unknowns === minUnknowns) {
      tied.push(line);
    }
  }
  if (tied.length === 0) return [-1, 0];
  let best = tied[0];
  let bestCount = Infinity;
  for (const line of tied) {
    const { isRow, idx, cells } = readLine(grid, puzzle, line);
    if (workLeft-- <= 0) break;
    const c = countCompletions(cells, isRow ? rows[idx] : cols[idx]);
    if (c < 0) return [-2, 0];
    if (c < bestCount) {
      bestCount = c;
      best = line;
      if (c === 1) break;
    }
  }
  return [best, bestCount];
}

function dfs(grid, puzzle, budget, depth) {
  if (countUnknown(grid) === 0) return true;
  if (budget.nodes-- <= 0 || workLeft <= budget.workFloor) return false;
  // Probing pays near the root; deeper nodes get one smaller round.
  if (depth <= 3) {
    const rounds = depth <= 1 ? 3 : 1;
    const cap = depth <= 1 ? 128 : 48;
    for (let round = 0; round < rounds; round++) {
      const before = countUnknown(grid);
      if (before === 0) return true;
      if (!probeRound(grid, puzzle, probeCandidates(grid, puzzle, cap), budget)) return false;
      if (countUnknown(grid) === before) break;
    }
  }
  if (countUnknown(grid) === 0) return true;
  const [line, count] = bestLine(grid, puzzle);
  if (line === -2) return false;
  if (line === -1) return countUnknown(grid) === 0;
  const { isRow, idx, cells } = readLine(grid, puzzle, line);
  const clue = isRow ? puzzle.rows[idx] : puzzle.cols[idx];
  const cellsCopy = Int8Array.from(cells);
  if (count <= LINE_BRANCH_MAX) {
    // Branch on whole-line completions.
    const completions = collectCompletions(cellsCopy, clue, LINE_BRANCH_MAX);
    for (const assign of completions) {
      if (budget.nodes <= 0 || workLeft <= budget.workFloor) return false;
      const next = Int8Array.from(grid);
      for (let t = 0; t < assign.length; t++) {
        next[cellOf(puzzle, isRow, idx, t)] = assign[t];
      }
      const seed = [line];
      for (let t = 0; t < assign.length; t++) seed.push(isRow ? puzzle.height + t : t);
      if (propagate(next, puzzle, seed) && dfs(next, puzzle, budget, depth + 1)) {
        grid.set(next);
        return true;
      }
    }
    return false;
  }
  // Branch on the most uncertain unknown cell of that line (marginal
  // closest to one half), trying the majority value first.
  lineMarginals(cellsCopy, clue);
  let bestT = -1;
  let bestDist = Infinity;
  for (let t = 0; t < cellsCopy.length; t++) {
    if (cellsCopy[t] !== UNKNOWN) continue;
    const dist = Math.abs(fillFrac[t] - 0.5);
    if (dist < bestDist) {
      bestDist = dist;
      bestT = t;
    }
  }
  if (bestT < 0) return false;
  const cell = cellOf(puzzle, isRow, idx, bestT);
  const y = Math.floor(cell / puzzle.width);
  const x = cell % puzzle.width;
  const order = fillFrac[bestT] >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    if (budget.nodes <= 0 || workLeft <= budget.workFloor) return false;
    const next = Int8Array.from(grid);
    next[cell] = v;
    if (propagate(next, puzzle, [y, puzzle.height + x]) && dfs(next, puzzle, budget, depth + 1)) {
      grid.set(next);
      return true;
    }
  }
  return false;
}

function solve(puzzle) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  // Per-puzzle work cap by size, so one hard puzzle cannot starve the set.
  const area = puzzle.width * puzzle.height;
  const cap = area <= 900 ? 60000 : area <= 2500 ? 120000 : 180000;
  const budget = { nodes: NODE_BUDGET, workFloor: Math.max(0, workLeft - cap) };
  if (propagate(grid, puzzle, allLines(puzzle))) {
    dfs(grid, puzzle, budget, 0);
  }
  // Whatever state the grid is in, answer in the stated format: unknown
  // cells go out as empty so the instance is always answered.
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(INPUT).sort();
// Solve smaller puzzles first so the shared work budget banks them before
// the large ones draw on it; the order is a function of the input only.
const puzzles = ids.map((id) => ({
  id,
  puzzle: parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')),
}));
puzzles.sort(
  (a, b) =>
    a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height ||
    (a.id < b.id ? -1 : 1),
);
for (const { id, puzzle } of puzzles) {
  const answer = solve(puzzle);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), answer);
}
