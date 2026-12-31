export interface Estimate {
  agent: number | null;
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

export function residual(move: Move, p: number) {
  const e = move.estimate;
  if (!e) return null;
  const v = p === 1 ? 0 : e.bootstrap;
  return (v - e.q) + (move.reward - p * v);
}

// Each edge is evaluated with one model and latent. The line uses the
// post-edge forecast; its candle starts at the chosen-action forecast.
// Rewards and discount time continue even when an estimate is skipped.
export class Forecast {
  readonly values: (number | null)[];
  readonly expected: (number | null)[] = [null];
  readonly surprise: (number | null)[] = [null];
  readonly revaluation: (number | null)[] = [null];
  readonly overrides: { first: number; last: number }[] = [];
  private earned = 0;
  private weight = 1;

  constructor(
    private readonly p: number,
    initial: number | null = null,
  ) {
    this.values = [initial];
  }

  append(move: Move) {
    const e = move.estimate;
    if (this.values.length === 1) this.values[0] = e === null ? null : e.q + e.gap;
    const before = this.values.at(-1) ?? null;
    const chosen = e === null ? null : this.earned + this.weight * e.q;
    const revision =
      e === null || before === null ? null : this.earned + this.weight * (e.q + e.gap) - before;
    this.earned += this.weight * move.reward;
    const nextWeight = this.weight - this.p * this.weight;
    const after =
      move.terminated || nextWeight === 0
        ? this.earned
        : e === null
          ? null
          : this.earned + nextWeight * e.bootstrap;
    if (move.override !== null) {
      const step = this.values.length;
      const run = this.overrides.at(-1);
      if (run && run.last + 1 === step) run.last = step;
      else this.overrides.push({ first: step, last: step });
    }
    this.values.push(after);
    this.expected.push(chosen);
    this.surprise.push(e === null ? null : this.weight * residual(move, this.p)!);
    this.revaluation.push(revision);
    this.weight = nextWeight;
  }
}

export function reevaluate(moves: Move[], values: number[][], version: number, z: number[]): Move[] {
  if (values.length !== moves.length + 1) throw Error("Incomplete trajectory");
  return moves.map((move, t) => {
    const q = values[t];
    // Reviewing a path changes its estimates, never the actions sampled on it.
    const agent = move.estimate?.agent ?? null;
    const action = move.override ?? agent;
    if (action === null) throw Error("Missing recorded action");
    const bootstrap = move.terminated ? 0 : Math.max(...values[t + 1]);
    const gap = Math.max(...q) - q[action];
    return { ...move, version, z, estimate: { agent, q: q[action], bootstrap, gap } };
  });
}
