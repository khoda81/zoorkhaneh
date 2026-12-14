import { expect, test } from "bun:test";
import { bindingKey, preferences, settings, type Welcome } from "./preferences";

const info: Welcome = {
  env: "CartPole-v1",
  devices: ["cpu:0"],
  defaultLimit: 200,
  limitCeiling: 300,
  gamma: 0.99,
  fps: 50,
  actions: 2,
  latentDim: 1,
  observationBytes: 16,
  token: "tab",
  resumed: false,
  iceServers: [],
};

test("action bindings follow physical keys across keyboard layouts", () => {
  const { keys } = preferences(info, { keys: { "a+d": 1 } });
  const a = bindingKey({ code: "KeyA", key: "ش" });
  const d = bindingKey({ code: "KeyD", key: "ی" });
  expect(keys[a + "+" + d]).toBe(1);
  expect(bindingKey({ code: "KeyA", key: "a" })).toBe(a);
  expect(bindingKey({ code: "Digit1", key: "۱" })).toBe("1");
  expect(bindingKey({ code: "Comma", key: "و" })).toBe(",");
  expect(bindingKey({ code: "NumpadEnter", key: "Enter" })).toBe("enter");
});

test("a fresh player follows the environment and leaves collection off", () => {
  const local = preferences(info, {});
  expect(local.keys).toEqual({ a: 0, d: 1 });
  expect(settings(local)).toEqual({
    rate: 50,
    videoFps: 50,
    device: "cpu:0",
    latent: "episode",
    limit: null,
    recording: "off",
    autoReset: true,
    remember: false,
    preview: true,
    refreshEpisode: false,
    refreshMs: 1000,
    refreshSteps: null,
  });
});

test("saved settings are checked against the current session", () => {
  expect(
    preferences(info, {
      device: "gone",
      limit: 301,
      latent: [1, 2],
      keys: { a: 2 },
      steps: 0,
      interval: 0,
      rate: Infinity,
      videoFps: -1,
      gap: NaN,
    }),
  ).toEqual(preferences(info, {}));
});

test("independent refresh triggers and playback rates survive a local round trip", () => {
  const original = preferences(info, {
    refreshEpisode: true,
    periodic: true,
    steps: 23,
    interval: 4500,
    rate: 100,
    videoFps: 10,
    latent: [0.5],
    keys: { "a+d": 1 },
    pauseBlur: true,
    gap: 2,
  });
  const restored = preferences(info, JSON.parse(JSON.stringify(original)));
  expect(restored).toEqual(original);
  const remote = settings(restored);
  expect(remote).toMatchObject({
    refreshEpisode: true,
    refreshSteps: 23,
    refreshMs: 4500,
    rate: 100,
    videoFps: 10,
  });
  for (const key of ["keys", "pauseBlur", "gap", "token"]) expect(remote).not.toHaveProperty(key);
  expect(settings({ ...restored, timed: false })).toMatchObject({
    refreshEpisode: true,
    refreshMs: null,
    refreshSteps: 23,
  });
});
