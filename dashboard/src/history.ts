export interface Status {
  submittedUpdates: bigint;
  completedUpdates: bigint;
  replaySize: bigint;
  loss?: number;
  trainerElapsedMicros: bigint;
  reportedAt: { microsSinceUnixEpoch: bigint };
}

export interface Point extends Status {
  elapsed: number;
  rate: number | null;
}

export class History {
  readonly points: Point[] = [];
  generation = 0;
  private startedAt: bigint | undefined;

  constructor(private readonly capacity = 3600) {}

  add(row: Status): boolean {
    let previous = this.points.at(-1);
    const stamp = row.trainerElapsedMicros;
    if (previous && (stamp < previous.trainerElapsedMicros ||
                     row.completedUpdates < previous.completedUpdates)) {
      this.points.length = 0;
      this.generation++;
      this.startedAt = undefined;
      previous = undefined;
    }
    if (previous && stamp === previous.trainerElapsedMicros &&
        row.completedUpdates === previous.completedUpdates &&
        row.submittedUpdates === previous.submittedUpdates &&
        row.replaySize === previous.replaySize &&
        row.loss === previous.loss) return false;
    this.startedAt ??= stamp;
    const seconds = previous ? Number(stamp - previous.trainerElapsedMicros) / 1e6 : 0;
    this.points.push({
      ...row,
      loss: Number.isFinite(row.loss) ? row.loss : undefined,
      elapsed: Number(stamp - this.startedAt) / 1e6,
      rate: previous && seconds > 0 ? Number(row.completedUpdates - previous.completedUpdates) / seconds : null,
    });
    if (this.points.length > this.capacity) this.points.shift();
    return true;
  }
}
