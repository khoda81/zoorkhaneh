export interface Welcome {
  env: string;
  devices: string[];
  defaultLimit: number | null;
  limitCeiling: number | null;
  gamma: number;
  fps: number;
  actions: number;
  latentDim: number;
  observationBytes: number;
  token: string;
  resumed: boolean;
  iceServers: RTCIceServer[];
}

export interface Preferences {
  rate: number;
  videoFps: number;
  autoReset: boolean;
  pauseBlur: boolean;
  preview: boolean;
  remember: boolean;
  recording: "off" | "all" | "overrides";
  limit: number | null;
  refreshEpisode: boolean;
  timed: boolean;
  interval: number;
  periodic: boolean;
  steps: number;
  device: string;
  latent: "episode" | "step" | number[];
  keys: Record<string, number>;
  gap: number | null;
}

// Keep the same compact names in saved chords and on the action buttons.
const bindingNames: Record<string, string> = {
  Space: " ",
  ShiftLeft: "shift",
  ShiftRight: "shift",
  Backquote: "`",
  Minus: "-",
  Equal: "=",
  BracketLeft: "[",
  BracketRight: "]",
  Backslash: "\\",
  Semicolon: ";",
  Quote: "'",
  Comma: ",",
  Period: ".",
  Slash: "/",
};

export function bindingKey({ code, key }: Pick<KeyboardEvent, "code" | "key">) {
  if (!code || code === "Unidentified" || code.startsWith("Numpad")) return key.toLowerCase();
  if (/^(Key[A-Z]|Digit\d)$/.test(code)) return code.slice(-1).toLowerCase();
  return bindingNames[code] ?? code.toLowerCase();
}

const car = { s: 4, a: 1, d: 2, w: 3, q: 0 };
const defaults: Record<string, Record<string, number>> = {
  "CartPole-v1": { a: 0, d: 1 },
  "MountainCar-v0": { a: 0, s: 1, d: 2 },
  "Acrobot-v1": { a: 0, s: 1, d: 2 },
  "LunarLander-v3": { s: 0, a: 1, w: 2, d: 3 },
  "CarRacing-v3": car,
  "CarRacingCNN-v3": car,
  "Zoorkhaneh-DoorKey-8x8-v0": { a: 0, d: 1, w: 2, q: 3, s: 4, e: 5, x: 6 },
};

function positive(n: number) {
  return Number.isFinite(n) && 0 < n;
}

export function preferences(info: Welcome, saved: Partial<Preferences>): Preferences {
  const z = saved.latent;
  const keys = saved.keys;
  const initial = defaults[info.env.split(":").at(-1)!] ?? {};
  return {
    rate: saved.rate !== undefined && positive(saved.rate) ? saved.rate : info.fps,
    videoFps: saved.videoFps !== undefined && positive(saved.videoFps) ? saved.videoFps : info.fps,
    pauseBlur: saved.pauseBlur === true,
    autoReset: saved.autoReset !== false,
    preview: saved.preview !== false,
    remember: saved.remember === true,
    recording: saved.recording === "all" || saved.recording === "overrides" ? saved.recording : "off",
    limit:
      saved.limit != null &&
      Number.isSafeInteger(saved.limit) &&
      0 < saved.limit &&
      (info.limitCeiling === null || saved.limit <= info.limitCeiling)
        ? saved.limit
        : null,
    refreshEpisode: saved.refreshEpisode === true,
    timed: saved.timed !== false,
    interval:
      saved.interval !== undefined && Number.isFinite(saved.interval) && 1 <= saved.interval
        ? saved.interval
        : 1000,
    periodic: saved.periodic === true,
    steps:
      saved.steps !== undefined && Number.isSafeInteger(saved.steps) && 0 < saved.steps ? saved.steps : 1,
    device: saved.device && info.devices.includes(saved.device) ? saved.device : info.devices[0],
    latent:
      z === "step" ||
      (Array.isArray(z) &&
        z.length === info.latentDim &&
        z.every((v) => Number.isFinite(v) && -10 <= v && v <= 10))
        ? z
        : "episode",
    keys:
      keys &&
      typeof keys === "object" &&
      !Array.isArray(keys) &&
      Object.entries(keys).every(
        ([key, action]) => key && Number.isInteger(action) && 0 <= action && action < info.actions,
      )
        ? keys
        : { ...initial },
    gap: saved.gap != null && positive(saved.gap) ? saved.gap : null,
  };
}

// Only the simulation settings cross the wire. Keyboard bindings and view
// preferences remain private to this browser.
export function settings(p: Preferences) {
  return {
    rate: p.rate,
    videoFps: p.videoFps,
    autoReset: p.autoReset,
    preview: p.preview,
    recording: p.recording,
    remember: p.remember,
    limit: p.limit,
    device: p.device,
    latent: p.latent,
    refreshEpisode: p.refreshEpisode,
    refreshMs: p.timed ? p.interval : null,
    refreshSteps: p.periodic ? p.steps : null,
  };
}
