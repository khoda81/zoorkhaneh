import { expect, test } from "bun:test";
import { forecast, forecastGeometry, reevaluate, type Move } from "./trajectory";

const move = {
  reward: 1,
  version: 7,
  z: [0.2],
  terminated: false,
  truncated: false,
  override: 0,
  estimate: { agent: 1, q: 4, bootstrap: 6, gap: 2 },
} satisfies Move;

test("an anticipated override lowers the forecast without surprise", () => {
  const end = {
    ...move,
    override: null,
    terminated: true,
    estimate: { agent: 1, q: 6, bootstrap: 0, gap: 0 },
  };
  expect(forecast([move, end], 0.5)).toEqual({
    values: [6, 4, 1.5],
    expected: [null, 4, 4],
    surprise: [null, 0, -2.5],
    revaluation: [null, 0, 0],
    overrides: [1],
  });
});

test("positive surprise can coexist with a falling forecast", () => {
  const path = [{ ...move, estimate: { ...move.estimate, bootstrap: 8 } }];
  const result = forecast(path, 0.5);
  expect(result.values).toEqual([6, 5]);
  expect(result.expected).toEqual([null, 4]);
  expect(result.surprise).toEqual([null, 1]);
});

test("skipped overrides leave gaps but do not reset earned reward or discount", () => {
  const path = [move, { ...move, override: 0, estimate: null }, move];
  const live = forecast(path, 0.5);
  expect(live.values).toEqual([6, 4, null, 2.5]);
  expect(live.expected).toEqual([null, 4, null, 2.5]);
  expect(live.surprise).toEqual([null, 0, null, 0]);
  expect(live.revaluation).toEqual([null, 0, null, null]);
  const rescored = reevaluate(path, [[4, 6], [4, 6], [4, 6], [6, 2]], 8, [-1]);
  expect(forecast(rescored, 0.5).values).toEqual([6, 4, 3, 2.5]);
  expect(forecast(rescored, 0.5).surprise).toEqual([null, 0, 0, 0]);
  expect(path[1].estimate).toBeNull();
});

test("changing the evaluator is revaluation, not surprise", () => {
  const next = {
    ...move,
    version: 8,
    z: [0.8],
    override: null,
    estimate: { agent: 1, q: 10, bootstrap: 8, gap: 0 },
  };
  const result = forecast([move, next], 0.5);
  expect(result.values).toEqual([6, 4, 3.5]);
  expect(result.expected).toEqual([null, 4, 6]);
  expect(result.surprise).toEqual([null, 0, -2.5]);
  expect(result.revaluation).toEqual([null, 0, 2]);
});

test("empty, terminal, truncated and zero-discount forecasts", () => {
  expect(forecast([], 0.5, 12).values).toEqual([12]);
  expect(forecast([], 0.5).values).toEqual([null]);
  expect(forecast([{ ...move, override: 0, estimate: null, terminated: true }], 0.5).values).toEqual([null, 1]);
  expect(forecast([{ ...move, truncated: true }], 0.5).values).toEqual([6, 4]);
  expect(forecast([move, move], 0).values).toEqual([6, 1, 1]);
  expect(forecast([move, move], 0).surprise).toEqual([null, -3, -0]);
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

test("forecast geometry uses only actual endpoints and groups candles by sign", () => {
  const g = forecastGeometry([100, 105, 97, null, 96], [null, 102, 110, null, 96]);
  expect(g.range).toEqual([95.3, 110.7]);
  expect(g.positive).toEqual({
    x: [1 - 0.31, 1 + 0.31, 1 + 0.31, 1 - 0.31, null],
    y: [102, 102, 105, 105, null],
  });
  expect(g.negative.y).toEqual([110, 110, 97, 97, null]);
});

test("forecast geometry handles empty, flat, and negative paths without forcing zero", () => {
  expect(forecastGeometry([null], [null]).range).toBeUndefined();
  expect(forecastGeometry([100], [null]).range).toEqual([99, 101]);
  expect(forecastGeometry([-100, -90], [null, -95]).range).toEqual([-100.5, -89.5]);
  expect(forecastGeometry([0], [null]).range).toEqual([-1e-6, 1e-6]);
});
