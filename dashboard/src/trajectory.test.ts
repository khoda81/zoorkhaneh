import { expect, test } from "bun:test";
import { accumulate, reevaluate, type Move } from "./trajectory";

const move = {
  reward: 1,
  version: 7,
  z: [0.2],
  terminated: false,
  truncated: false,
  override: 0,
  estimate: { agent: 1, q: 4, bootstrap: 6, gap: 2 },
} satisfies Move;

test("a perfectly anticipated override reduces the forecast without TD error", () => {
  const end = {
    ...move,
    override: null,
    terminated: true,
    estimate: { agent: 1, q: 2, bootstrap: 0, gap: 0 },
  };
  const path = [move, end];
  expect(accumulate(path, 0.5, true)).toEqual({ td: [0, 0, -0.5], net: [0, -2, -2.5], overrides: [1] });
  expect(accumulate(path, 0.5, false).td).toEqual([0, 0, -1]);
  expect(accumulate(path, 0, true).td).toEqual([0, -3, -3]);
});

test("skipped overrides split the measured path instead of inventing residuals", () => {
  const path = [move, { ...move, override: 0, estimate: null }, move];
  const live = accumulate(path, 0.5, true);
  expect(live.td).toEqual([0, 0, null, 0]);
  expect(live.net).toEqual([0, -2, null, -2]);
  const rescored = reevaluate(
    path,
    [
      [4, 6],
      [4, 6],
      [4, 6],
      [6, 2],
    ],
    8,
    [-1],
  );
  expect(accumulate(rescored, 0.5, true).td).toEqual([0, 0, 0, 0]);
  expect(path[1].estimate).toBeNull();
});

test("review keeps the actual actions and uses the real truncation successor", () => {
  const path = [
    { ...move, override: null },
    { ...move, truncated: true },
  ];
  const values = [
    [9, 2],
    [5, 7],
    [6, 3],
  ];
  const review = reevaluate(path, values, 10, [1, 2]);
  expect(review[0].estimate).toEqual({ agent: 0, q: 2, gap: 7, bootstrap: 7 });
  expect(review[1].estimate).toEqual({ agent: 1, q: 5, gap: 2, bootstrap: 6 });
  expect(
    reevaluate([{ ...move, terminated: true }], values.slice(0, 2), 10, [1])[0].estimate?.bootstrap,
  ).toBe(0);
  expect(() => reevaluate(path, [], 10, [1])).toThrow();
});
