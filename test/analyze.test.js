import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { analyze, canConfirmSavings, METRICS, mulberry32 } from '../dist/index.js';

const cli = fileURLToPath(new URL('../bin/prove-it.js', import.meta.url));
const demo = fileURLToPath(new URL('../examples/demo/prove-it.config.json', import.meta.url));
const arms = [{ name: 'baseline' }, { name: 'candidate' }];

/** One row per cost. The other metrics stay equal in both arms. */
function rows(task, arm, costs) {
  return costs.map((costUsd, run) => ({
    task, arm, run, passed: true, costUsd, totalTokens: 1000, linesChanged: 10, durationMs: 60000, error: null,
  }));
}
const compare = (results) => analyze(results, { arms, compareTo: 'baseline' }).comparisons.candidate;

test('one task with three runs per arm is too little for a verdict, however far apart the costs are', () => {
  const c = compare([...rows('t', 'baseline', [0.30, 0.31, 0.32]), ...rows('t', 'candidate', [0.10, 0.11, 0.12])]);
  assert.ok(c.costUsd.hi < 0, 'the interval alone would call this a win');
  assert.equal(c.costUsd.outcome, 'same');
  assert.equal(c.verdict, 'INCONCLUSIVE');
});

test('a steady saving is found even when tasks differ a lot in size', () => {
  const noise = [0.95, 1, 1.05];
  const results = [0.1, 0.3, 1, 3, 10].flatMap((size, i) => [
    ...rows(`t${i}`, 'baseline', noise.map((x) => x * size)),
    ...rows(`t${i}`, 'candidate', noise.map((x) => x * size * 0.7)),
  ]);
  const c = compare(results);
  assert.equal(c.costUsd.outcome, 'better');
  assert.ok(c.costUsd.hi < 0);
  assert.ok(Math.abs(c.costUsd.rel + 0.3) < 1e-9);
  assert.equal(c.verdict, 'PROVEN');
  assert.deepEqual(compare(results), c, 're-reporting the same rows gives the same numbers');
});

test('identical arms rarely get a firm verdict', () => {
  const rnd = mulberry32(4242);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  let firm = 0;
  for (let i = 0; i < 200; i++) {
    const results = [];
    for (let t = 0; t < 5; t++) {
      const size = Math.exp(0.2 * gauss());
      for (const arm of ['baseline', 'candidate']) {
        for (let run = 0; run < 3; run++) {
          const v = () => size * Math.exp(0.3 * gauss());
          results.push({
            task: `t${t}`, arm, run, passed: rnd() < 0.7, error: null,
            costUsd: v(), totalTokens: 1e5 * v(), linesChanged: 50 * v(), durationMs: 3e5 * v(),
          });
        }
      }
    }
    if (compare(results).verdict !== 'INCONCLUSIVE') firm++;
  }
  // 5% of 200 is 10. 19 leaves room for simulation error.
  assert.ok(firm <= 19, `${firm} of 200 identical comparisons got a firm verdict`);
});

test('a task with values in only one arm does not move the difference', () => {
  const shared = ['a', 'b', 'c'].flatMap((t) => [
    ...rows(t, 'baseline', [1, 1.1, 0.9]), ...rows(t, 'candidate', [1, 0.9, 1.1]),
  ]);
  const c = compare([
    ...shared, ...rows('expensive', 'baseline', [50, 51, 52]), ...rows('expensive', 'candidate', [null, null, null]),
  ]);
  assert.ok(Math.abs(c.costUsd.diff) < 1e-9);
  assert.deepEqual(c.costUsd.n, [9, 9]);
  assert.equal(c.costUsd.outcome, 'same');
});

test('arms that share no task are not compared', () => {
  const c = compare([...rows('a', 'baseline', [9, 9, 9, 9, 9]), ...rows('b', 'candidate', [1, 1, 1, 1, 1])]);
  assert.equal(c.costUsd.diff, null);
  for (const m of METRICS) assert.equal(c[m.key].outcome, 'unknown');
  assert.equal(c.verdict, 'INCONCLUSIVE');
});

test('unequal run counts per task do not flip the direction', () => {
  // The candidate is dearer on both tasks but ran the cheap one more often, so its plain average is lower.
  const c = compare([
    ...rows('cheap', 'baseline', [1, 1.1]), ...rows('cheap', 'candidate', [2, 2.1, 2, 2.1, 2, 2.1, 2, 2.1]),
    ...rows('dear', 'baseline', [10, 10.1, 10, 10.1, 10, 10.1, 10, 10.1]), ...rows('dear', 'candidate', [11, 11.1]),
  ]);
  assert.ok(c.costUsd.diff > 0);
  assert.equal(c.costUsd.outcome, 'worse');
});

test('a shuffle and a pooled interval that disagree on direction give no verdict', () => {
  // One baseline run on the cheap task and one candidate run on the dear one, so the interval has to pool.
  const c = compare([
    ...rows('cheap', 'baseline', [1]), ...rows('cheap', 'candidate', Array(24).fill(2)),
    ...rows('dear', 'baseline', Array(24).fill(10)), ...rows('dear', 'candidate', [11]),
  ]);
  assert.ok(c.costUsd.hi < 0 && c.costUsd.pValue <= 0.05);
  assert.equal(c.costUsd.outcome, 'same');
});

test('the smallest plans that can confirm a saving are the documented ones', () => {
  for (const [tasks, runs] of [[1, 5], [2, 3], [3, 2], [8, 1]]) assert.equal(canConfirmSavings(tasks, runs), true, `${tasks}x${runs}`);
  for (const [tasks, runs] of [[1, 4], [1, 3], [2, 2], [7, 1], [0, 5]]) assert.equal(canConfirmSavings(tasks, runs), false, `${tasks}x${runs}`);
});

test('plan warns when the design is too small to confirm a saving', () => {
  const plan = (runs) => execFileSync(process.execPath, [cli, 'plan', '-c', demo, '--runs', runs], { encoding: 'utf8' });
  assert.match(plan('4'), /too small to confirm/);
  assert.doesNotMatch(plan('5'), /too small to confirm/);
});

test('a real drop in pass rate is not hidden by the correction for the other metrics', () => {
  // 19 of 20 passes against 12 of 20: p is under 0.05, but a correction over five metrics would dismiss it.
  const failFirst = (list, n) => list.map((r) => ({ ...r, passed: r.run >= n }));
  const results = ['a', 'b', 'c', 'd'].flatMap((t, i) => [
    ...failFirst(rows(t, 'baseline', [1, 1, 1, 1, 1]), i < 1 ? 1 : 0),
    ...failFirst(rows(t, 'candidate', [1, 1, 1, 1, 1]), 2),
  ]);
  const c = compare(results);
  assert.ok(c.passed.pValue > 0.01 && c.passed.pValue <= 0.05, `p=${c.passed.pValue}`);
  assert.equal(c.verdict, 'HURTS');
});
