import { expect, test } from "bun:test";
import { History, type Status } from "./history";

const row = (n: number, micros: number, dbMicros = micros, loss?: number): Status => ({
  submittedUpdates: BigInt(n), completedUpdates: BigInt(n),
  replaySize: 20n, loss, trainerElapsedMicros: BigInt(micros),
  reportedAt: { microsSinceUnixEpoch: BigInt(dbMicros) },
});

test("uses trainer clock despite database reporting jitter and coalescing", () => {
  const h = new History();
  // Actual rate: 800 updates/s; the DB frame loop alternates 25/50 ms.
  h.add(row(32, 40_000, 50_000));
  h.add(row(64, 80_000, 75_000));
  h.add(row(96, 120_000, 125_000));
  // An intermediate report is coalesced.
  h.add(row(160, 200_000, 200_000));
  expect(h.points.map(p => p.rate)).toEqual([null, 800, 800, 800]);
  expect(h.points.map(p => p.elapsed)).toEqual([0, .04, .08, .16]);
});

test("ignores duplicate snapshots even after database reconnect", () => {
  const h = new History();
  expect(h.add(row(10, 1_000_000, 5_000_000, .1))).toBe(true);
  expect(h.add(row(10, 1_000_000, 6_000_000, .1))).toBe(false);
  expect(h.points).toHaveLength(1);
});

test("resets on counter or trainer clock restart", () => {
  const h = new History();
  h.add(row(10, 1_000_000));
  h.add(row(30, 3_000_000));
  expect(h.points[1]?.rate).toBe(10);
  h.add(row(0, 4_000_000));
  expect(h.generation).toBe(1);
  expect(h.points[0]?.rate).toBeNull();
  h.add(row(1, 100_000));
  expect(h.generation).toBe(2);
  expect(h.points).toHaveLength(1);
  expect(h.points[0]?.elapsed).toBe(0);
});

test("bounded history, finite loss, no division by zero", () => {
  const h = new History(2);
  h.add(row(1, 1_000_000));
  h.add(row(2, 1_000_000, 2_000_000, NaN));
  expect(h.points[1]?.rate).toBeNull();
  h.add(row(3, 3_000_000));
  expect(h.points).toHaveLength(2);
  expect(h.points[0]?.loss).toBeUndefined();
  expect(h.points[1]?.elapsed).toBe(2);
});

test("wall throughput includes pauses and does not invent updates", () => {
  const h = new History();
  h.add(row(32, 40_000));
  h.add(row(32, 80_000));
  h.add(row(64, 120_000));
  expect(h.points.map(p => p.rate)).toEqual([null, 0, 800]);
});
