/** Small, dependency-free statistics used by prove-it. All randomness is seeded so reports are reproducible. */

export interface WilsonInterval {
  p: number | null;
  lo: number | null;
  hi: number | null;
}

export interface BootstrapOptions {
  iters?: number;
  seed?: number;
  alpha?: number;
}

export interface BootstrapInterval {
  diff: number | null;
  lo: number | null;
  hi: number | null;
  rel: number | null;
  n: [number, number];
}

/** One task's values as [baseline runs, candidate runs]. */
export type Stratum = readonly [
  ReadonlyArray<number | null | undefined>,
  ReadonlyArray<number | null | undefined>,
];

export type OutcomeJudgment = 'better' | 'worse' | 'same' | 'unknown';

export function mean(xs: ReadonlyArray<number | null | undefined>): number | null {
  const v = xs.filter(isNum);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
}

export function median(xs: ReadonlyArray<number | null | undefined>): number | null {
  const v = xs.filter(isNum).sort((a, b) => a - b);
  if (!v.length) return null;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

export function stdev(xs: ReadonlyArray<number | null | undefined>): number {
  const v = xs.filter(isNum);
  if (v.length < 2) return 0;
  const m = mean(v)!;
  return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1));
}

/** Wilson score interval for a proportion (95% by default). */
export function wilson(successes: number, n: number, z = 1.959964): WilsonInterval {
  if (!n) return { p: null, lo: null, hi: null };
  const p = successes / n;
  const denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return {
    p,
    lo: successes === 0 ? 0 : Math.max(0, center - half),
    hi: successes === n ? 1 : Math.min(1, center + half),
  };
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Percentile bootstrap CI for mean(b) - mean(a).
 * Returns { diff, lo, hi, rel, n } where rel is diff / |mean(a)| (null if mean(a) is 0).
 */
export function bootstrapDiff(
  a: ReadonlyArray<number | null | undefined>,
  b: ReadonlyArray<number | null | undefined>,
  { iters = 4000, seed = 1337, alpha = 0.05 }: BootstrapOptions = {},
): BootstrapInterval {
  const A = a.filter(isNum);
  const B = b.filter(isNum);
  if (!A.length || !B.length) {
    return { diff: null, lo: null, hi: null, rel: null, n: [A.length, B.length] };
  }
  const ma = mean(A)!;
  const mb = mean(B)!;
  const rnd = mulberry32(seed);
  const diffs = new Float64Array(iters);
  for (let i = 0; i < iters; i++) {
    let sa = 0;
    let sb = 0;
    for (let j = 0; j < A.length; j++) sa += A[(rnd() * A.length) | 0];
    for (let j = 0; j < B.length; j++) sb += B[(rnd() * B.length) | 0];
    diffs[i] = sb / B.length - sa / A.length;
  }
  diffs.sort();
  const lo = diffs[Math.floor((alpha / 2) * iters)];
  const hi = diffs[Math.min(iters - 1, Math.ceil((1 - alpha / 2) * iters) - 1)];
  return {
    diff: mb - ma,
    lo,
    hi,
    rel: ma ? (mb - ma) / Math.abs(ma) : null,
    n: [A.length, B.length],
  };
}

/** Tasks with at least one value on both sides, and the share of all their runs that each one holds. */
function completeStrata(strata: ReadonlyArray<Stratum>): { a: number[]; b: number[]; weight: number }[] {
  const kept = strata
    .map(([a, b]) => ({ a: a.filter(isNum), b: b.filter(isNum) }))
    .filter(({ a, b }) => a.length && b.length);
  const total = kept.reduce((sum, { a, b }) => sum + a.length + b.length, 0);
  return kept.map(({ a, b }) => ({ a, b, weight: (a.length + b.length) / total }));
}

/**
 * Like bootstrapDiff, but resamples inside each task, so tasks of different size do not widen the interval.
 * With equal run counts the difference is the same as mean(b) - mean(a) over all runs.
 * Falls back to bootstrapDiff for a single task, or when a task has one run on a side and so shows no spread.
 */
export function stratifiedBootstrapDiff(
  strata: ReadonlyArray<Stratum>,
  { iters = 4000, seed = 1337, alpha = 0.05 }: BootstrapOptions = {},
): BootstrapInterval {
  const tasks = completeStrata(strata);
  const A = tasks.flatMap(({ a }) => a);
  const B = tasks.flatMap(({ b }) => b);
  if (tasks.length < 2 || tasks.some(({ a, b }) => a.length < 2 || b.length < 2)) {
    return bootstrapDiff(A, B, { iters, seed, alpha });
  }
  const rnd = mulberry32(seed);
  const resampledError = (v: number[], m: number): number => {
    let sum = 0;
    for (let j = 0; j < v.length; j++) sum += v[(rnd() * v.length) | 0];
    // Resampling n values understates their spread by sqrt((n - 1) / n), which matters at 2 to 5 runs per task.
    return (sum / v.length - m) * Math.sqrt(v.length / (v.length - 1));
  };
  const means = tasks.map(({ a, b }) => [mean(a)!, mean(b)!]);
  const ma = tasks.reduce((sum, { weight }, t) => sum + weight * means[t][0], 0);
  const mb = tasks.reduce((sum, { weight }, t) => sum + weight * means[t][1], 0);
  const diffs = new Float64Array(iters);
  for (let i = 0; i < iters; i++) {
    let d = mb - ma;
    tasks.forEach(({ a, b, weight }, t) => {
      d += weight * (resampledError(b, means[t][1]) - resampledError(a, means[t][0]));
    });
    diffs[i] = d;
  }
  diffs.sort();
  return {
    diff: mb - ma,
    lo: diffs[Math.floor((alpha / 2) * iters)],
    hi: diffs[Math.min(iters - 1, Math.ceil((1 - alpha / 2) * iters) - 1)],
    rel: ma ? (mb - ma) / Math.abs(ma) : null,
    n: [A.length, B.length],
  };
}

/**
 * Two-sided Monte Carlo permutation test over repeated runs: shuffles the arm labels inside each task.
 * The smallest p it can give is set by the design. One task with 3 runs per arm never goes below 0.1.
 */
export function stratifiedPermutationTest(
  strata: ReadonlyArray<Stratum>,
  { iters = 20000, seed = 1337 }: Pick<BootstrapOptions, 'iters' | 'seed'> = {},
): { diff: number | null; pValue: number | null; n: [number, number] } {
  if (!Number.isSafeInteger(iters) || iters < 1) throw new RangeError('iters must be a positive integer');
  let scale = 0;
  const tasks = completeStrata(strata).map(({ a, b, weight }) => {
    const values = [...a, ...b];
    for (const v of values) scale = Math.max(scale, Math.abs(v));
    // weight * (mean(b) - mean(a)), written so that only the sum of b changes between shuffles.
    const perB = weight * (1 / a.length + 1 / b.length);
    return { values, na: a.length, nb: b.length, perB, offset: (weight * values.reduce((x, y) => x + y, 0)) / a.length };
  });
  const n: [number, number] = [tasks.reduce((s, t) => s + t.na, 0), tasks.reduce((s, t) => s + t.nb, 0)];
  if (!tasks.length) return { diff: null, pValue: null, n };
  const statistic = (): number => {
    let d = 0;
    for (const { values, na, perB, offset } of tasks) {
      let sum = 0;
      for (let i = na; i < values.length; i++) sum += values[i];
      d += perB * sum - offset;
    }
    return d;
  };
  const diff = statistic();
  if (Math.min(...n) < MIN_N) return { diff, pValue: null, n };

  // Equal splits can differ in the last digits because the values are added in another order.
  const observed = Math.abs(diff) - 1e-9 * scale;
  const rnd = mulberry32(seed);
  let extreme = 0;
  for (let i = 0; i < iters; i++) {
    for (const { values, na } of tasks) {
      for (let j = values.length - 1; j >= na; j--) {
        const k = (rnd() * (j + 1)) | 0;
        const v = values[j];
        values[j] = values[k];
        values[k] = v;
      }
    }
    if (Math.abs(statistic()) >= observed) extreme++;
  }
  return { diff, pValue: (extreme + 1) / (iters + 1), n };
}

/** Holm-adjusted p values: comparing each with 0.05 keeps the chance of any false alarm at 5%. Nulls stay null. */
export function holm(pValues: ReadonlyArray<number | null>): (number | null)[] {
  const order = pValues.flatMap((p, i) => (p == null ? [] : [{ p, i }])).sort((x, y) => x.p - y.p);
  const adjusted: (number | null)[] = pValues.map(() => null);
  let floor = 0;
  order.forEach(({ p, i }, rank) => {
    floor = Math.max(floor, Math.min(1, p * (order.length - rank)));
    adjusted[i] = floor;
  });
  return adjusted;
}

/** Two-sided Monte Carlo permutation test. Each [baseline, candidate] pair
 * represents one independent task. Swap labels only within complete pairs. */
export function pairedPermutationTest(
  pairs: ReadonlyArray<readonly [number | null | undefined, number | null | undefined]>,
  { iters = 4000, seed = 1337 }: Pick<BootstrapOptions, 'iters' | 'seed'> = {},
): { diff: number | null; pValue: number | null; n: number } {
  if (!Number.isSafeInteger(iters) || iters < 1) throw new RangeError('iters must be a positive integer');
  const deltas: number[] = [];
  for (const [a, b] of pairs) {
    if (isNum(a) && isNum(b)) deltas.push(b - a);
  }
  const n = deltas.length;
  const diff = mean(deltas);
  if (n < MIN_N) return { diff, pValue: null, n };

  // All permutations have the same denominator, so compare absolute sums.
  const observed = Math.abs(deltas.reduce((sum, d) => sum + d, 0));
  const rnd = mulberry32(seed);
  let extreme = 0;
  for (let i = 0; i < iters; i++) {
    let sum = 0;
    for (const d of deltas) sum += rnd() < 0.5 ? d : -d;
    if (Math.abs(sum) >= observed) extreme++;
  }
  // Include the observed assignment so a finite sample never reports zero.
  return { diff, pValue: (extreme + 1) / (iters + 1), n };
}

/** Fewer runs than this per arm are never called significant: a bootstrap of 1–2 values is meaningless. */
export const MIN_N = 3;

/** Is the CI entirely on one side of 0? returns 'better' | 'worse' | 'same' | 'unknown' given which direction is good. */
export function judge(
  ci: Pick<BootstrapInterval, 'lo' | 'hi'> & { n?: [number, number] },
  lowerIsBetter: boolean,
): OutcomeJudgment {
  if (ci.lo == null || ci.hi == null) return 'unknown';
  if (ci.n && Math.min(...ci.n) < MIN_N) return 'unknown';
  if (ci.lo === 0 && ci.hi === 0) return 'same';
  if (ci.hi < 0) return lowerIsBetter ? 'better' : 'worse';
  if (ci.lo > 0) return lowerIsBetter ? 'worse' : 'better';
  return 'same';
}

function isNum(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}
