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

// A skipped estimate is a gap. Restart at the next measured transition.
// The live evaluator can change between edges, never within one residual.
export function accumulate(moves: Move[], gamma: number, discounted: boolean) {
  const td: (number | null)[] = [0];
  const net: (number | null)[] = [0];
  const overrides: number[] = [];
  let weight = 1;
  for (const move of moves) {
    if (move.estimate === null) {
      td.push(null);
      net.push(null);
      weight = 1;
      continue;
    }
    const delta = residual(move, gamma)!;
    if (move.override !== null) overrides.push(td.length);
    td.push((td.at(-1) ?? 0) + weight * delta);
    net.push((net.at(-1) ?? 0) + weight * (delta - move.estimate.gap));
    if (discounted) weight *= gamma;
  }
  return { td, net, overrides };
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
