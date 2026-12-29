import type { ArmConfig, TaskSpec } from './config.js';
import {
  mean,
  median,
  stdev,
  wilson,
  stratifiedBootstrapDiff,
  stratifiedPermutationTest,
  holm,
  judge,
  type BootstrapInterval,
  type OutcomeJudgment,
  type Stratum,
  type WilsonInterval,
} from './stats.js';

export type MetricKey = 'passed' | 'costUsd' | 'totalTokens' | 'linesChanged' | 'durationMs';
export type NumericMetricKey = Exclude<MetricKey, 'passed'>;
export type MetricFormat = 'pct' | 'usd' | 'int' | 'ms';
export type VerdictKind = 'PROVEN' | 'MIXED' | 'INCONCLUSIVE' | 'WORSE' | 'HURTS';

export interface MetricSpec {
  key: MetricKey;
  label: string;
  lowerIsBetter: boolean;
  fmt: MetricFormat;
  /** Minimum absolute difference required before calling an interval practically significant (filters sub-second spawn jitter). */
  minAbsDiff?: number;
}

export interface RunRecord {
  task: string;
  arm: string;
  run: number;
  passed: boolean;
  costUsd: number | null;
  inputTokens: number | null;
  outputTokens: number | null;
  totalTokens: number | null;
  turns: number | null;
  durationMs: number | null;
  linesChanged: number | null;
  linesAdded: number | null;
  linesRemoved: number | null;
  filesChanged: number | null;
  agentExit: number | null;
  timedOut: boolean;
  agentFailed?: boolean;
  error: string | null;
  verifyOutput: string;
  patch: string;
  workspace?: string;
}

export interface MetricSummary {
  mean: number | null;
  median: number | null;
  stdev: number;
  n: number;
}

export interface ArmSummary {
  runs: number;
  passes: number;
  passRate: WilsonInterval;
  errors: number;
  costUsd: MetricSummary;
  totalTokens: MetricSummary;
  linesChanged: MetricSummary;
  durationMs: MetricSummary;
}

export interface MetricComparison extends BootstrapInterval {
  /** Permutation p value, Holm-adjusted across the efficiency metrics, unadjusted for pass rate. null when there are too few values. */
  pValue: number | null;
  outcome: OutcomeJudgment;
}

export type ArmMetricComparisons = Record<MetricKey, MetricComparison>;

export interface ArmComparison extends ArmMetricComparisons {
  verdict: VerdictKind;
  headline: string;
}

export interface TaskArmSummary {
  runs: number;
  passes: number;
  costUsd: number | null;
  linesChanged: number | null;
  durationMs: number | null;
}

export interface PerTaskSummary {
  id: string;
  arms: Record<string, TaskArmSummary>;
}

export interface ExperimentAnalysis {
  compareTo: string;
  arms: string[];
  summary: Record<string, ArmSummary>;
  comparisons: Record<string, ArmComparison>;
  perTask: PerTaskSummary[];
  totalRuns: number;
}

export interface AnalyzeOptions {
  arms: ReadonlyArray<Pick<ArmConfig, 'name'>>;
  compareTo: string;
  tasks?: ReadonlyArray<Pick<TaskSpec, 'id'>>;
}

export const METRICS: readonly MetricSpec[] = [
  { key: 'passed', label: 'Pass rate', lowerIsBetter: false, fmt: 'pct' },
  { key: 'costUsd', label: 'Cost (USD)', lowerIsBetter: true, fmt: 'usd' },
  { key: 'totalTokens', label: 'Tokens', lowerIsBetter: true, fmt: 'int' },
  { key: 'linesChanged', label: 'Lines changed', lowerIsBetter: true, fmt: 'int' },
  { key: 'durationMs', label: 'Agent time', lowerIsBetter: true, fmt: 'ms', minAbsDiff: 500 },
];

const ALPHA = 0.05;
/** Keeps the shuffles independent of the bootstrap draws, which use seeds from 1000. */
const SHUFFLE_SEED = 1_000_000;

/** False when even a perfect split of the runs could not confirm a change in cost, tokens, code or time. */
export function canConfirmSavings(tasks: number, runsPerArm: number): boolean {
  let splits = 1; // ways to deal 2n runs into two arms of n
  for (let k = 1; k <= runsPerArm; k++) splits *= (runsPerArm + k) / k;
  return 2 / splits ** tasks <= ALPHA / (METRICS.length - 1);
}

function values(rows: ReadonlyArray<RunRecord>, key: MetricKey): number[] {
  return rows
    .map((r) => (key === 'passed' ? (r.passed ? 1 : 0) : r[key]))
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
}

/** The metric's values grouped by task, as [reference arm, candidate arm]. */
function byTask(ref: ReadonlyArray<RunRecord>, rows: ReadonlyArray<RunRecord>, key: MetricKey): Stratum[] {
  return [...new Set(ref.map((r) => r.task))].map((task) => [
    values(ref.filter((r) => r.task === task), key),
    values(rows.filter((r) => r.task === task), key),
  ]);
}

function summarizeMetric(rows: ReadonlyArray<RunRecord>, key: NumericMetricKey): MetricSummary {
  const v = values(rows, key);
  return { mean: mean(v), median: median(v), stdev: stdev(v), n: v.length };
}

/** Aggregate raw results into per-arm stats, comparisons against the reference arm and a verdict. */
export function analyze(
  results: ReadonlyArray<RunRecord>,
  { arms, compareTo, tasks }: AnalyzeOptions,
): ExperimentAnalysis {
  const armNames = arms.map((a) => a.name);
  const byArm: Record<string, RunRecord[]> = Object.fromEntries(
    armNames.map((n) => [n, results.filter((r) => r.arm === n)]),
  );

  const summary: Record<string, ArmSummary> = {};
  for (const name of armNames) {
    const rows = byArm[name];
    const passes = rows.filter((r) => r.passed).length;
    summary[name] = {
      runs: rows.length,
      passes,
      passRate: wilson(passes, rows.length),
      errors: rows.filter((r) => r.error).length,
      costUsd: summarizeMetric(rows, 'costUsd'),
      totalTokens: summarizeMetric(rows, 'totalTokens'),
      linesChanged: summarizeMetric(rows, 'linesChanged'),
      durationMs: summarizeMetric(rows, 'durationMs'),
    };
  }

  const ref = byArm[compareTo] || [];
  const comparisons: Record<string, ArmComparison> = {};
  armNames
    .filter((n) => n !== compareTo)
    .forEach((name, i) => {
      const rows = byArm[name];
      const c = {} as ArmMetricComparisons;
      const seed = 1000 + i * 31;
      const strata = METRICS.map((m) => byTask(ref, rows, m.key));
      const tests = strata.map((s, j) => stratifiedPermutationTest(s, { seed: SHUFFLE_SEED + seed + j }));
      // Pass rate decides HURTS, so it is tested on its own: sharing the correction would hide real regressions.
      const pValues = [tests[0].pValue, ...holm(tests.slice(1).map((t) => t.pValue))];
      METRICS.forEach((m, j) => {
        const ci = stratifiedBootstrapDiff(strata[j], { seed: seed + j });
        const pValue = pValues[j];
        const judged = judge(ci, m.lowerIsBetter);
        // The pooled fallback interval can point the other way when tasks have unequal run counts.
        const agrees = pValue != null && pValue <= ALPHA && Math.sign(tests[j].diff!) === Math.sign(ci.diff!);
        const rawOutcome = judged === 'unknown' || agrees ? judged : 'same';
        const outcome =
          m.minAbsDiff != null &&
          ci.diff != null &&
          Math.abs(ci.diff) < m.minAbsDiff &&
          (rawOutcome === 'better' || rawOutcome === 'worse')
            ? 'same'
            : rawOutcome;
        c[m.key] = { ...ci, pValue, outcome };
      });
      comparisons[name] = { ...c, verdict: verdict(c, summary[name].passes), headline: headline(c, rows.length) };
    });

  const perTask: PerTaskSummary[] = (tasks || []).map((t) => ({
    id: t.id,
    arms: Object.fromEntries(
      armNames.map((n) => {
        const rows = byArm[n].filter((r) => r.task === t.id);
        return [
          n,
          {
            runs: rows.length,
            passes: rows.filter((r) => r.passed).length,
            costUsd: mean(values(rows, 'costUsd')),
            linesChanged: mean(values(rows, 'linesChanged')),
            durationMs: mean(values(rows, 'durationMs')),
          },
        ];
      }),
    ),
  }));

  return { compareTo, arms: armNames, summary, comparisons, perTask, totalRuns: results.length };
}

/** Alias for programmatic TypeScript API ergonomics. */
export const analyzeResults = analyze;

/**
 * HURTS   = pass rate significantly worse.
 * PROVEN  = pass rate significantly better (correctness wins over efficiency; trade-offs show in the headline),
 *           or pass rate unchanged and at least one efficiency metric better with no significant regression.
 * MIXED   = some metric significantly better, some significantly worse (pass rate not worse).
 * INCONCLUSIVE = nothing is significant.
 */
export function verdict(c: ArmMetricComparisons, armPasses?: number): VerdictKind {
  if (c.passed.outcome === 'worse') return 'HURTS';
  if (c.passed.outcome === 'better') return 'PROVEN';
  if (armPasses === 0) return 'INCONCLUSIVE';
  const outcomes = METRICS.map((m) => c[m.key].outcome);
  const better = outcomes.includes('better');
  const worse = outcomes.includes('worse');
  if (better && !worse) return 'PROVEN';
  if (better && worse) return 'MIXED';
  if (worse) return 'WORSE';
  return 'INCONCLUSIVE';
}

const HEADLINE_NAMES: Record<NumericMetricKey, string> = {
  costUsd: 'cost',
  totalTokens: 'tokens',
  linesChanged: 'code',
  durationMs: 'time',
};

/** Short human headline, e.g. "−18% cost · +12 pts pass rate · 40 runs". */
export function headline(c: ArmMetricComparisons, runs: number): string {
  const parts: string[] = [];
  if (c.passed.outcome !== 'same' && c.passed.outcome !== 'unknown' && c.passed.diff != null) {
    const pts = Math.round(c.passed.diff * 100);
    parts.push(`${pts > 0 ? '+' : '−'}${Math.abs(pts)} pts pass rate`);
  }
  for (const key of ['costUsd', 'totalTokens', 'linesChanged', 'durationMs'] as const) {
    const x = c[key];
    if ((x.outcome === 'better' || x.outcome === 'worse') && x.rel != null) {
      const pct = Math.round(x.rel * 100);
      parts.push(`${pct > 0 ? '+' : '−'}${Math.abs(pct)}% ${HEADLINE_NAMES[key]}`);
    }
  }
  if (!parts.length) parts.push('no significant effect');
  return `${parts.slice(0, 2).join(' · ')} · ${runs} runs`;
}
