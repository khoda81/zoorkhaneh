import "./player.css";
import { decimalTicks } from "@qbar/qbar";
import { defineQDial, defineQSlider, type QDialElement, type QSliderElement } from "@qbar/qbar/element";
import {
  Bot,
  User,
  FastForward,
  Play,
  Pause,
  StepForward,
  RotateCcw,
  RefreshCw,
  MonitorPause,
  Repeat2,
  createElement,
} from "lucide";
import { episodeChart } from "./episode-chart";
import { normalQuantile } from "./normal";
import { maximum, reevaluate, residual, type Move } from "./trajectory";

defineQSlider();
defineQDial();

type RenderMode = "paused" | "play" | "turbo";

// TODO: We should store these in localStorage and persist them
// TODO: These values should be client controlled not server, eventually migrate out of --vsync flag and --fps and others
interface Welcome {
  env: string;
  devices?: string[];
  defaultLimit: number | null;
  limitCeiling: number | null;
  gamma: number;
  fps: number;
  rate: number;
  renderMode: RenderMode;
  vsync: boolean;
  refreshSeconds: number;
  actions: number;
  keys: Record<string, number>;
  recording: string;
  observationBytes: number;
}
interface State {
  device?: string;
  version: number;
  step: number;
  limit: number | null;
  episode: number;
  score: number;
  done: boolean;
  q: number[] | null;
  z: number[];
  mode: string;
  move?: Move;
  review?: number[][];
  retained: boolean;
  recorder: string;
  dropped: number;
  error?: string;
  inferMs: number | null;
  renderMs?: number;
  encodeMs?: number;
}
type Command =
  | { op: "step"; override: number | null; recording: string }
  | { op: "reset"; remember: boolean }
  | { op: "device"; device: string }
  | { op: "limit"; steps: number | null }
  | { op: "mode"; mode: string }
  | { op: "pin"; index: number; value: number }
  | { op: "review" | "poll" | "refresh" };

const el = (id: string) => document.getElementById(id)!;
const field = (id: string) => el(id) as HTMLInputElement;
const text = (id: string, value: string) => {
  const node = el(id);
  if (node.textContent !== value) node.textContent = value;
};
const canvas = el("frame") as HTMLCanvasElement;
const context = canvas.getContext("2d", { alpha: false })!;
const decoder = new TextDecoder();
const mint = "#60e6bc",
  gold = "#ffdb69",
  muted = "#a4b2c7";
const play = createElement(Play);
const pause = createElement(Pause);
el("single").append(createElement(StepForward));
el("turbo").append(createElement(FastForward));
el("reset").append(createElement(RotateCcw));
el("refresh").append(createElement(RefreshCw));
el("pause-blur").append(createElement(MonitorPause));
el("auto-reset").append(createElement(Repeat2));
const bot = createElement(Bot, { "aria-label": "Agent" }).outerHTML;
const user = createElement(User, { "aria-label": "Human" }).outerHTML;
function picks(agent: number | null, human: number | null) {
  function pick(icon: string, n: number | null, color: string) {
    return n === null ? "" : `<span style="color:${color}">${icon}${n}</span>`;
  }
  return pick(bot, agent, agent === human ? mint : gold) + pick(user, human, mint);
}
function format(n: number | null) {
  if (n === null) return "—";
  const label = String(+n.toPrecision(6));
  return label.length <= 10 ? label : n.toExponential(4);
}

const limit = field("limit");
const progress = el("episode-progress") as HTMLProgressElement;
const devices = el("device") as HTMLSelectElement;
const dial = el("gap") as QDialElement;
// Signed gap Q - max Q increases to the right. At p = 1/2 it equals
// the dial value. Keep the two drag endpoints finite and strictly negative.
dial.track = (center) => (p) =>
  -center * Math.log2(Math.max(Number.EPSILON, Math.min(1 - Number.EPSILON, p)));
dial.scale = decimalTicks();
dial.format = (value) => format(-value);
dial.oninput = () => {
  // No float32 action values can differ outside this interval.
  dial.value = Math.max(-(2 ** 129), Math.min(-(2 ** -149), dial.value!));
  autoGap = false;
  actions();
};

let socket: WebSocket | undefined;
let info: Welcome;
let state: State | undefined;
let moves: Move[] = [];
let review: Move[] | undefined;
const policy = el("policy") as HTMLSelectElement;
const fps = el("fps") as QDialElement;
const interval = el("interval") as QDialElement;
// qbar 0.4.1's duration scale overflows at the finite upper endpoint.
// Decimal ticks keep the full range and the scheduler uses milliseconds.
interval.format = (ms) => (ms < 1000 ? format(ms) + "ms" : format(ms / 1000) + "s");
const defaultInterval = () => 1000 * (info.refreshSeconds ?? 1);

// Positive quantities use an exponential track with the selection as median.
// QDial requires finite drag endpoints, so use the full positive range of JS numbers.
function bindDial(dial: QDialElement, defaultValue: () => number, update: () => void) {
  dial.scale = decimalTicks();
  dial.track = (median) => (p) =>
    Math.max(Number.MIN_VALUE, Math.min(Number.MAX_VALUE, median * (-Math.log1p(-p) / Math.LN2)));
  dial.oninput = update;
  const reset = () => {
    dial.value = defaultValue();
    update();
  };
  dial.ondblclick = reset;
  dial.addEventListener(
    "keydown",
    (e) => {
      if (e.key !== "Home") return;
      e.preventDefault();
      e.stopPropagation();
      reset();
    },
    { capture: true },
  );
}

const enabled = (id: string) => el(id).ariaPressed === "true";
const atEpisodeEnd = () => state?.done && !enabled("auto-reset");
let mode: RenderMode | "hold" = "paused";
let busy = false;
let nextAt = 0;
let nextPolicy = Infinity;
let timer: number | undefined;
let animation: number | undefined;
let sent = 0;
let graph: ReturnType<typeof episodeChart> | undefined;
let binding: number | null = null;
let autoGap = true;
const pending: Command[] = [];
const held = new Set<string>();
let tap: number | null = null;
let bindings = new Map<string, number>();
function override() {
  let match: number | null = null,
    length = 0;
  for (const [chord, i] of bindings) {
    const keys = chord.split("+");
    if (length < keys.length && keys.every((k) => held.has(k))) {
      length = keys.length;
      match = i;
    }
  }
  return match;
}

function controls() {
  const stopped = !!atEpisodeEnd();
  for (const id of ["single", "play", "turbo"]) field(id).disabled = stopped;
  const icon = mode === "paused" ? play : pause;
  if (el("play").firstChild !== icon) {
    const label = mode === "paused" ? "Play" : "Pause";
    el("play").replaceChildren(icon);
    el("play").setAttribute("aria-label", label);
    el("play").title = label + " · Space";
  }
  text("status", state?.done ? (moves.at(-1)?.terminated ? "Terminal" : "Truncated") : "");
  el("turbo").setAttribute("aria-pressed", String(mode === "turbo"));
  text("review", review ? "Back to live" : "Re-evaluate");
  field("review").title = state?.retained
    ? "Re-evaluate using the current policy and z"
    : "Enable Keep from reset, then reset";
  field("review").disabled = !state?.retained || !moves.length || mode !== "paused";
  el("record").classList.toggle("active", field("record").value !== "off");
}

function setMode(value: typeof mode) {
  mode = atEpisodeEnd() ? "paused" : value;
  if (mode === "paused") tap = null;
  nextAt = 0;
  controls();
  schedule();
}

function markRate(id: string, rate: number) {
  const p = -Math.expm1(-Math.LN2 * (rate / fps.value!));
  el(id).style.left = p * 100 + "%";
}

function showSpeed() {
  markRate("native-fps", info.fps);
  if (state?.renderMs !== undefined) markRate("render-fps", 1000 / state.renderMs);
  nextAt = 0;
  schedule();
}

function latents(s: State) {
  const area = el("latents");
  if (area.childElementCount !== s.z.length) {
    area.replaceChildren();
    s.z.forEach((_, index) => {
      const slider = document.createElement("q-slider") as QSliderElement;
      slider.setAttribute("aria-label", "Latent " + (index + 1));
      slider.orientation = "horizontal";
      slider.quantile = normalQuantile;
      slider.scale = decimalTicks();
      slider.oninput = () => {
        if (slider.value !== undefined && Number.isFinite(slider.value))
          send({ op: "pin", index, value: slider.value });
      };
      area.append(slider);
    });
  }
  area.querySelectorAll<QSliderElement>("q-slider").forEach((slider, i) => {
    const z = s.z[i];
    slider.title = "z" + (s.z.length === 1 ? "" : i + 1) + " · " + z.toFixed(4);
    if (!pending.some((c) => c.op === "pin" && c.index === i) && slider.value !== z) slider.value = z;
  });
  document
    .querySelectorAll<HTMLElement>("[data-mode]")
    .forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === s.mode)));
}

function actions() {
  if (!state) return;
  const q = state.q,
    human = override(),
    agent = q ? maximum(q) : null;
  el("picks").innerHTML = picks(agent, human);
  if (autoGap && q && agent !== null) {
    const gaps = q
      .map((v) => q[agent] - v)
      .filter((g) => 0 < g)
      .sort((a, b) => a - b);
    if (gaps.length) {
      const center = (gaps.length - 1) / 2;
      dial.value = -(gaps[Math.floor(center)] + gaps[Math.ceil(center)]) / 2;
      autoGap = false;
    }
  }
  const mid = -dial.value!;
  const dots = el("dots");
  const width = dots.clientWidth;
  const pins: { x: number; node: HTMLElement }[] = [];
  const bar = el("actions");
  if (bar.childElementCount !== info.actions) {
    bar.replaceChildren();
    for (let i = 0; i < info.actions; i++) {
      const b = document.createElement("button");
      b.onclick = () => {
        setMode("paused");
        binding = i;
        actions();
      };
      bar.append(b);
    }
  }
  for (const [i, b] of Array.from(bar.children as HTMLCollectionOf<HTMLButtonElement>).entries()) {
    const color = i === human ? mint : i === agent ? gold : muted;
    const key = [...bindings].find(([, a]) => a === i)?.[0];
    b.style.color = color;
    const label = binding === i ? "Press key…" : i + " · " + (key?.toUpperCase() ?? "Bind");
    if (b.textContent !== label) b.textContent = label;
    b.title = "Change binding for action " + i;
    if (!q || agent === null) continue;
    const gap = q[agent] - q[i],
      p = 2 ** (-gap / mid);
    const pin = document.createElement("div");
    const pos = p * width;
    pin.className = "pin";
    pin.style.zIndex = i === human ? "2" : i === agent ? "1" : "0";
    pin.style.left = p * 100 + "%";
    pin.style.color = color;
    pin.style.setProperty("--tint", color);
    b.title = "Q " + format(q[i]) + " · Gap " + format(gap) + " · Click to rebind";
    pin.innerHTML = "<b>" + i + "</b><i></i>";
    pins.push({ x: pos, node: pin });
  }
  // Stagger labels above the dial without moving the dots or obscuring ticks.
  pins.sort((a, b) => a.x - b.x);
  const rows = pins.some((pin, i) => i && pin.x - pins[i - 1].x < 31) ? 2 : 1;
  for (let side = 0; side < rows; side++) {
    const row = pins.filter((_, i) => i % rows === side);
    let next = 0;
    for (const [i, pin] of row.entries()) {
      if (side) pin.node.classList.add("raised");
      const x = Math.max(next, Math.min(pin.x, width - 31 * (row.length - i - 1)));
      pin.node.style.setProperty("--shift", x - pin.x + "px");
      if (width < x) pin.node.classList.add("crowded");
      next = x + 31;
    }
  }
  dots.replaceChildren(...pins.map((p) => p.node));
  if (!q) dots.textContent = state.done ? "Episode complete" : "Preview off";
}

function metrics() {
  const last = moves.at(-1);
  const estimate = last?.estimate;
  el("prior").innerHTML = last ? picks(estimate?.agent ?? null, last.override) : "—";
  text("td", format(last ? residual(last, info.gamma) : null));
  text("action-gap", format(estimate?.gap ?? null));
  el("prior").title = last ? "Reward " + format(last.reward) + " · Q " + format(estimate?.q ?? null) : "";
}

function replacePlot() {
  if (!state) return;
  graph ??= episodeChart(el("graph") as HTMLCanvasElement, (status) => {
    if (!review) text("analysis", status);
  });
  const initial = state.q?.length ? Math.max(...state.q) : null;
  graph.replace(info.gamma, initial, review ?? moves);
  if (review) text("analysis", "Re-evaluated · v" + review[0].version);
}

function send(c: Command) {
  if (socket?.readyState !== WebSocket.OPEN) return;
  if (c.op === "pin") {
    const old = pending.findIndex((p) => p.op === "pin" && p.index === c.index);
    if (0 <= old) pending.splice(old, 1);
  }
  pending.push(c);
  schedule();
}

function schedule(frameTime?: number) {
  clearTimeout(timer);
  if (animation !== undefined) cancelAnimationFrame(animation);
  animation = undefined;
  if (busy || socket?.readyState !== WebSocket.OPEN || el("player").hidden || document.hidden) return;
  const now = performance.now();
  const due = mode !== "paused" && nextAt <= (frameTime ?? now);
  const vsync = enabled("vsync");
  let c = pending.shift();
  if (!c && due && (!vsync || frameTime !== undefined)) c = step(override() ?? tap);
  if (!c && nextPolicy <= now) c = { op: "poll" };
  if (!c) {
    if (mode !== "paused" && vsync) animation = requestAnimationFrame(schedule);
    else {
      const wake = Math.min(mode === "paused" ? Infinity : nextAt, nextPolicy);
      // Browser timeout delays are signed 32-bit milliseconds.
      if (Number.isFinite(wake))
        timer = window.setTimeout(() => schedule(), Math.min(2 ** 31 - 1, Math.ceil(wake - now)));
    }
    return;
  }
  if (c.op === "step") {
    tap = null;
    if (state?.done) {
      if (!enabled("auto-reset")) return setMode("paused");
      c = reset();
    }
    if (mode !== "paused") {
      const t = frameTime ?? now;
      nextAt = mode === "turbo" ? 0 : Math.max(t, (nextAt || t) + 1000 / fps.value!);
    }
  }
  let update = policy.value === "timed" ? "live" : "hold";
  if (c.op !== "review") {
    if (
      c.op === "refresh" ||
      // TODO: episode should be a toggle independent of the periodic reload.
      (c.op === "reset" && ["episode", "step"].includes(policy.value)) ||
      (c.op === "step" && policy.value === "step")
    )
      update = "refresh";
    else if (nextPolicy <= now) update = mode === "paused" ? "refresh" : "prefetch";
    if (update === "prefetch" || update === "refresh") schedulePolicy(now);
  }
  busy = true;
  sent = now;
  socket.send(
    JSON.stringify({
      ...c,
      op: c.op === "refresh" ? "poll" : c.op,
      policy: info.renderMode ? update : undefined,
      preview: enabled("preview"),
    }),
  );
}

function schedulePolicy(now: number) {
  nextPolicy = policy.value === "timed" ? now + interval.value! : Infinity;
}

function step(action: number | null): Command {
  return { op: "step", override: action, recording: field("record").value };
}
function reset(): Command {
  return { op: "reset", remember: enabled("remember") };
}

async function receive(ws: WebSocket, data: ArrayBuffer | string) {
  if (socket !== ws) return;
  if (typeof data === "string") {
    info = JSON.parse(data);
    if (info.devices) {
      devices.replaceChildren(...info.devices.map((d) => new Option(d.toUpperCase(), d)));
      devices.hidden = false;
      devices.disabled = info.devices.length === 1;
    }
    limit.max = String(info.limitCeiling ?? Number.MAX_SAFE_INTEGER);
    limit.title =
      "Truncate on the next step at or beyond this limit. Clear to restore " +
      (info.defaultLimit == null ? "no limit" : info.defaultLimit + " steps");
    mode = el("player").hidden || document.hidden ? "paused" : (info.renderMode ?? "play");
    fps.value = info.rate;
    el("vsync").ariaPressed = String(info.vsync);
    el("policy-controls").hidden = !info.renderMode;
    policy.value = "timed";
    interval.value = defaultInterval();
    interval.hidden = !info.renderMode;
    schedulePolicy(performance.now());
    showSpeed();
    bindings = new Map(Object.entries(info.keys).map(([k, a]) => [k.toLowerCase().replaceAll(" ", ""), a]));
    text("game", info.env.split(":").at(-1)!);
    el("game").title = info.env;
    dial.value = -1;
    autoGap = true;
    text("discount", "γ " + info.gamma);
    field("record").value = info.recording;
    el("remember").ariaPressed = "false";
    el("remember").title = info.observationBytes + " bytes per observation · applies on reset";
    busy = false;
    send({ op: "poll" });
    return;
  }
  const length = new DataView(data).getUint32(0, true);
  const s: State = JSON.parse(decoder.decode(new Uint8Array(data, 4, length)));
  if (length + 4 < data.byteLength) {
    const bitmap = await createImageBitmap(
      new Blob([new Uint8Array(data, 4 + length)], { type: "image/jpeg" }),
    );
    if (socket !== ws) {
      bitmap.close();
      return;
    }
    if (!state || canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      el("session").style.setProperty("--frame-ratio", String(bitmap.width / bitmap.height));
    }
    context.drawImage(bitmap, 0, 0);
    bitmap.close();
    const painted = performance.now();
    markRate("render-fps", 1000 / s.renderMs!);
    el("render-fps").hidden = false;
    el("player-timing").title =
      "Render " + s.renderMs!.toFixed(2) + " ms · JPEG " + s.encodeMs!.toFixed(2) + " ms";
    text(
      "player-timing",
      format(s.inferMs === null ? null : +s.inferMs.toFixed(2)) +
      " ms inference · " +
      (painted - sent).toFixed(1) +
      " ms round trip · " +
      Math.ceil(data.byteLength / 1024) +
      " KiB",
    );
  }
  // Policy and control responses have no new video frame.
  s.renderMs ??= state?.renderMs;
  const resetPath = !state || s.episode !== state.episode;
  const latentChanged = state && (s.mode !== state.mode || s.z.some((v, i) => state?.z[i] !== v));
  const initialChanged =
    !s.step && state?.q?.reduce((a, b) => Math.max(a, b)) !== s.q?.reduce((a, b) => Math.max(a, b));
  state = s;
  if (resetPath) moves = [];
  if (resetPath || initialChanged || (review && (latentChanged || s.move))) {
    review = undefined;
    replacePlot();
  }
  if (s.move) {
    moves.push(s.move);
    graph!.append(s.move);
    if (atEpisodeEnd()) {
      held.delete("enter");
      setMode("paused");
    }
  }
  if (s.review) {
    review = reevaluate(moves, s.review, s.version, s.z);
    replacePlot();
  }
  text("version", "v" + s.version);
  if (s.device) devices.value = s.device;
  text("episode", String(s.episode));
  text("step", String(s.step));
  el("limit-edit").hidden = s.limit === undefined;
  if (document.activeElement !== limit && limit.value !== String(s.limit ?? ""))
    limit.value = String(s.limit ?? "");
  progress.hidden = s.limit == null;
  if (s.limit != null) {
    progress.max = s.limit;
    progress.value = s.step;
  }
  text("score", format(s.score));
  el("score").title = String(s.score);
  text("delivery", s.dropped ? s.dropped + " recording steps dropped" : "");
  text("player-error", s.error ?? (s.recorder.startsWith("error:") ? s.recorder : ""));
  el("session").hidden = false;
  el("offline").hidden = true;
  latents(s);
  actions();
  metrics();
  controls();
  busy = false;
  schedule();
}

function clearInput(pausePlayback = true) {
  held.clear();
  binding = null;
  tap = null;
  if (pausePlayback) pending.length = 0;
  if (state) {
    actions();
    if (pausePlayback || mode === "hold") setMode("paused");
  }
}

function connect() {
  if (socket) {
    socket.close();
    return;
  }
  state = undefined;
  busy = true;
  el("session").hidden = true;
  text("status", "Connecting…");
  text("connect", "Disconnect");
  const ws = new WebSocket("ws://127.0.0.1:8082");
  socket = ws;
  ws.binaryType = "arraybuffer";
  ws.onmessage = (e) =>
    receive(ws, e.data).catch((err) => {
      console.error(err);
      ws.close(4000, "Unable to render the player response");
    });
  ws.onclose = (e) => {
    if (socket !== ws) return;
    socket = undefined;
    clearInput();
    el("session").hidden = true;
    devices.hidden = true;
    el("offline").hidden = false;
    text("status", e.reason || "Disconnected");
    text("player-timing", "");
    text("connect", "Connect");
  };
}

function toggle() {
  setMode(mode === "paused" ? "play" : "paused");
}
function turbo() {
  setMode(mode === "turbo" ? "play" : "turbo");
}
el("connect").onclick = connect;
el("play").onclick = toggle;
el("turbo").onclick = turbo;
el("single").onclick = () => {
  setMode("paused");
  send(step(override()));
};
el("reset").onclick = () => {
  clearInput();
  send(reset());
};
el("review").onclick = () => {
  if (review) {
    review = undefined;
    replacePlot();
    metrics();
    controls();
  } else if (state?.retained) send({ op: "review" });
};
for (const button of document.querySelectorAll<HTMLButtonElement>("#player button.toggle")) {
  button.onclick = () => {
    button.ariaPressed = String(!enabled(button.id));
    if (button.id === "preview") send({ op: "poll" });
    if (button.id === "vsync") schedule();
    if (button.id === "auto-reset" && state?.done) setMode("paused");
  };
}
el("record").onchange = controls;
bindDial(fps, () => info.fps, showSpeed);
bindDial(interval, defaultInterval, () => {
  schedulePolicy(performance.now());
  schedule();
});
policy.onchange = () => {
  interval.hidden = policy.value !== "timed";
  schedulePolicy(performance.now());
  policy.blur();
  send({ op: policy.value === "timed" ? "refresh" : "poll" });
};
el("refresh").onclick = () => send({ op: "refresh" });
limit.onchange = () => {
  if (!limit.checkValidity()) {
    limit.reportValidity();
    limit.value = String(state?.limit ?? "");
    return;
  }
  send({ op: "limit", steps: limit.value === "" ? null : limit.valueAsNumber });
};
devices.onchange = () => {
  send({ op: "device", device: devices.value });
  devices.blur();
};
document
  .querySelectorAll<HTMLButtonElement>("[data-mode]")
  .forEach((b) => (b.onclick = () => send({ op: "mode", mode: b.dataset.mode! })));

function active() {
  return state && socket?.readyState === WebSocket.OPEN && !el("player").hidden;
}
// Mouse clicks shouldn't arm buttons for the next Enter or Space shortcut.
el("player").addEventListener("click", (e) => {
  if (e.detail && e.target instanceof Element) e.target.closest("button")?.blur();
});
window.addEventListener("keydown", (e) => {
  if (!active() || e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey) return;
  const key = e.key.toLowerCase();
  if (e.repeat) {
    if (key === "enter" && held.has(key)) {
      e.preventDefault();
      if (mode === "paused") setMode("hold");
    }
    return;
  }
  if (binding !== null) {
    e.preventDefault();
    if (key !== "escape" && ![" ", "enter", "f1", "f2", "f3", "f4", "+"].includes(key)) {
      for (const [chord, i] of bindings) if (i === binding) bindings.delete(chord);
      if (key !== "backspace") bindings.set(key, binding);
    }
    binding = null;
    actions();
    return;
  }
  if (
    (e.target instanceof HTMLInputElement && e.target.type === "number") ||
    e.target instanceof HTMLSelectElement
  ) {
    if (key === "escape" && e.target === limit) limit.value = String(state?.limit ?? "");
    if (key === "enter" || key === "escape") e.target.blur();
    return;
  }
  if (
    (e.target instanceof HTMLInputElement || e.target instanceof HTMLButtonElement) &&
    (key === " " || key === "enter") &&
    e.target.matches(":focus-visible")
  )
    return;
  if (key === " ") toggle();
  else if (key === "enter") {
    if (mode === "paused" && !field("single").disabled) {
      held.add(key);
      send(step(override()));
    }
  } else if (key === "f3") {
    if (info.devices && !devices.disabled)
      send({ op: "device", device: info.devices[(devices.selectedIndex + 1) % info.devices.length] });
  } else if (key === "f4") turbo();
  else if (key === "f1" || key === "f2") {
    const mode = key === "f1" ? "all" : "overrides";
    field("record").value = field("record").value === mode ? "off" : mode;
    controls();
  } else if ([...bindings.keys()].some((chord) => chord.split("+").includes(key))) {
    held.add(key);
    const action = override();
    actions();
    if (mode !== "paused") tap = action;
    else if (action !== null && !held.has("enter") && !field("single").disabled) send(step(action));
  } else return;
  e.preventDefault();
});
window.addEventListener("keyup", (e) => {
  const key = e.key.toLowerCase();
  if (held.delete(key)) actions();
  if (key === "enter" && mode === "hold") setMode("paused");
});
window.addEventListener("blur", () => clearInput(enabled("pause-blur")));
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearInput(enabled("pause-blur"));
  else schedule();
});
window.addEventListener("pagehide", () => socket?.close());
export function showPlayer(visible: boolean) {
  if (!visible) {
    clearInput();
    return;
  }
  if (!socket) connect();
  else if (state) {
    schedule();
  }
}
