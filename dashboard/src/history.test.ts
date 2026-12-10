import { expect, test } from "bun:test";
import { History, type Status } from "./history";

const row = (n: number, seconds: number, loss?: number): Status => ({
  targetUpdates: 100n, submittedUpdates: BigInt(n), completedUpdates: BigInt(n),
  replaySize: 20n, loss, reportedAt: { microsSinceUnixEpoch: BigInt(seconds) * 1000000n },
});

test("uses database timestamps, ignores duplicate snapshots, resets on restart", () => {
  const h = new History();
  expect(h.add(row(10, 1, .1))).toBe(true);
  expect(h.add(row(10, 1, .1))).toBe(false);
  h.add(row(30, 3));
  expect(h.points).toHaveLength(2);
  expect(h.points[1]?.rate).toBe(10);
  expect(h.points[1]?.elapsed).toBe(2);
  expect(h.points[1]?.loss).toBeUndefined();
  h.add(row(0, 4));
  expect(h.points).toHaveLength(1);
  expect(h.generation).toBe(1);
  expect(h.points[0]?.rate).toBeNull();
  expect(h.points[0]?.elapsed).toBe(0);
});

test("bounded history, finite loss, no division by zero", () => {
  const h = new History(2);
  h.add(row(1, 1));
  h.add(row(2, 2, NaN));
  h.add(row(3, 3));
  expect(h.points).toHaveLength(2);
  expect(h.points[0]?.loss).toBeUndefined();
  expect(h.points[1]?.elapsed).toBe(2);
});
