export interface Estimate {
  agent: number;
  q: number;
  bootstrap: number;
  gap: number;
}

export type Move = {
  version: number;
  z: number[];
  reward: number;
  terminated: boolean;
  truncated: boolean;
} & ({ override: number; estimate: Estimate | null } | { override: null; estimate: Estimate });

export function maximum(q: number[]) {
  return q.reduce((best, value, i) => (q[best] < value ? i : best), 0);
}

export function residual(move: Move, gamma: number) {
  const e = move.estimate;
  return e && move.reward + gamma * e.bootstrap - e.q;
}

// Each edge is evaluated with one model and latent. The line uses the
// post-edge forecast; its candle starts at the chosen-action forecast.
// Rewards and discount time continue even when an estimate is skipped.
export function forecast(moves: Move[], gamma: number, initial: number | null = null) {
  const values: (number | null)[] = [moves.length
    ? moves[0].estimate === null ? null : moves[0].estimate.q + moves[0].estimate.gap
    : initial];
  const expected: (number | null)[] = [null];
  const surprise: (number | null)[] = [null];
  const revaluation: (number | null)[] = [null];
  const overrides: number[] = [];
  let earned = 0;
  let weight = 1;
  for (const move of moves) {
    const e = move.estimate;
    const before = values.at(-1) ?? null;
    const chosen = e === null ? null : earned + weight * e.q;
    const revision = e === null || before === null ? null : earned + weight * (e.q + e.gap) - before;
    earned += weight * move.reward;
    const nextWeight = weight * gamma;
    const after = move.terminated || nextWeight === 0
      ? earned : e === null ? null : earned + nextWeight * e.bootstrap;
    if (move.override !== null && after !== null) overrides.push(values.length);
    values.push(after);
    expected.push(chosen);
    surprise.push(e === null ? null : weight * residual(move, gamma)!);
    revaluation.push(revision);
    weight = nextWeight;
  }
  return { values, expected, surprise, revaluation, overrides };
}

// Batch the rectangles by sign rather than rendering one SVG bar per step.
// Coordinates are in data units, so candle area remains proportional to TD.
export function forecastGeometry(values: (number | null)[], expected: (number | null)[]) {
  const positive = { x: [] as (number | null)[], y: [] as (number | null)[] };
  const negative = { x: [] as (number | null)[], y: [] as (number | null)[] };
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const after = values[i];
    const before = expected[i];
    if (after !== null) {
      min = Math.min(min, after);
      max = Math.max(max, after);
    }
    if (before === null || after === null) continue;
    min = Math.min(min, before);
    max = Math.max(max, before);
    if (before === after) continue;
    const candle = after > before ? positive : negative;
    candle.x.push(i - 0.31, i + 0.31, i + 0.31, i - 0.31, null);
    candle.y.push(before, before, after, after, null);
  }
  const span = max - min;
  const pad = span > 0 ? 0.05 * span : Math.max(1e-6, Math.abs(min) * 0.01);
  const range = min <= max ? [min - pad, max + pad] : undefined;
  return { positive, negative, range };
}

export function reevaluate(moves: Move[], values: number[][], version: number, z: number[]): Move[] {
  if (values.length !== moves.length + 1) throw Error("Incomplete trajectory");
  return moves.map((move, t) => {
    const q = values[t];
    const agent = maximum(q);
    const action = move.override === null ? move.estimate.agent : move.override;
    const bootstrap = move.terminated ? 0 : Math.max(...values[t + 1]);
    return { ...move, version, z, estimate: { agent, q: q[action], bootstrap, gap: q[agent] - q[action] } };
  });
}
