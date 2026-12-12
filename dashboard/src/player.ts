import "./player.css";
import { decimalTicks } from "@qbar/qbar";
import { defineQDial, defineQSlider, type QDialElement, type QSliderElement } from "@qbar/qbar/element";
import { Bot, User, FastForward, Play, Pause, StepForward, RotateCcw, createElement } from "lucide";
import Plotly from "plotly.js-basic-dist-min";
import { normalQuantile } from "./normal";
import { forecast, forecastGeometry, maximum, reevaluate, residual, type Move } from "./trajectory";

defineQSlider();
defineQDial();

interface Welcome {
  env: string;
  devices?: string[];
  defaultLimit: number | null;
  limitCeiling: number | null;
  gamma: number;
  fps: number;
  rate: number | "inf";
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
  | { op: "review" | "poll" };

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
  muted = "#a4b2c7",
  red = "#f87171";
const play = createElement(Play);
const pause = createElement(Pause);
el("single").append(createElement(StepForward));
el("turbo").append(createElement(FastForward));
el("reset").append(createElement(RotateCcw));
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
dial.track = (center) => (p) => -center * Math.log2(Math.max(1e-6, Math.min(1 - 1e-6, p)));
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
let rate = 0;
let savedRate = 0;
let busy = false;
let nextAt = 0;
let timer: number | undefined;
let sent = 0;
let drawing = false;
let dirty = false;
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
  const icon = rate === 0 ? play : pause;
  if (el("play").firstChild !== icon) {
    const label = rate === 0 ? "Play" : "Pause";
    el("play").replaceChildren(icon);
    el("play").setAttribute("aria-label", label);
    el("play").title = label + " · Space";
  }
  text("status", state?.done ? (moves.at(-1)?.terminated ? "Terminal" : "Truncated") : "");
  if (document.activeElement !== field("fps") && field("fps").valueAsNumber !== rate)
    field("fps").value = rate === Infinity ? "" : String(rate);
  field("fps").placeholder = rate === Infinity ? "∞" : "0";
  el("turbo").setAttribute("aria-pressed", String(rate === Infinity));
  text("review", review ? "Back to live" : "Re-evaluate");
  field("review").title = state?.retained
    ? "Re-evaluate using the current policy and z"
    : "Enable Keep from reset, then reset";
  field("review").disabled = !state?.retained || !moves.length || rate !== 0;
  el("record").classList.toggle("active", field("record").value !== "off");
}

function updateRate(value: number) {
  rate = value;
  if (rate === 0) tap = null;
  if (0 < rate && rate !== Infinity) savedRate = rate;
  controls();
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
        updateRate(0);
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
    b.title = "Action " + i + " · Q " + q[i] + " · Gap " + format(gap);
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
  el("prior").title = last
    ? "v" +
      last.version +
      " · z " +
      last.z.map(format).join(", ") +
      " · Reward " +
      last.reward +
      " · Q " +
      format(estimate?.q ?? null) +
      " · Bootstrap " +
      format(estimate?.bootstrap ?? null)
    : "";
}

async function plot() {
  if (!dirty || drawing || !state || el("player").hidden) return;
  drawing = true;
  dirty = false;
  const path = review ?? moves;
  const initial = state.q?.length ? Math.max(...state.q) : null;
  const { values, expected, surprise, revaluation, overrides } = forecast(path, info.gamma, initial);
  const x = values.map((_, i) => i);
  const { positive, negative, range } = forecastGeometry(values, expected);
  const labels = [
    "Reset",
    ...path.map(
      (m, t) =>
        "v" +
        m.version +
        " · z " +
        m.z.map(format).join(", ") +
        "<br>Reward " +
        m.reward +
        " · Gap " +
        format(m.estimate?.gap ?? null) +
        "<br>Q " +
        format(m.estimate?.q ?? null) +
        " · Bootstrap " +
        format(m.estimate?.bootstrap ?? null) +
        "<br>Chosen forecast " + format(expected[t + 1]) +
        " · Surprise " + format(surprise[t + 1]) +
        "<br>Revaluation " + format(revaluation[t + 1]),
    ),
  ];
  const axis = { gridcolor: "#293343", zerolinecolor: "#66758a", tickfont: { color: muted } };
  text(
    "analysis",
    review
      ? "Re-evaluated · v" + path[0].version + " · z " + path[0].z.map(format).join(", ")
      : path.some((m) => !m.estimate)
        ? "Live · missing estimates"
        : revaluation.some((r) => r !== null && Math.abs(r) > 1e-6)
          ? "Live · includes revaluation"
          : "Live",
  );
  try {
    await Plotly.react(
      "graph",
      [
        ...([{ data: positive, color: mint }, { data: negative, color: red }]).map(({ data, color }) => ({
          ...data,
          type: "scatter",
          mode: "lines",
          connectgaps: false,
          fill: "toself",
          fillcolor: color,
          line: { width: 0 },
          opacity: 0.65,
          hoverinfo: "skip",
        })),
        {
          x,
          y: values,
          type: "scatter",
          mode: "lines",
          marker: { size: 4, color: muted },
          name: "Forecast",
          line: { color: muted, width: 2.5 },
          customdata: labels,
          hovertemplate: "Forecast %{y:.6~g}<br>%{customdata}<extra></extra>",
        },
        {
          x,
          y: values.map((v, i) => (values[i - 1] == null && values[i + 1] == null) ? v : null),
          type: "scatter",
          mode: "markers",
          marker: { size: 4, color: muted },
          hoverinfo: "skip",
        },
        {
          x: overrides,
          y: overrides.map((i) => values[i]),
          type: "scatter",
          mode: "markers",
          name: "Override",
          marker: { size: 10, symbol: "diamond", color: gold },
        },
      ],
      {
        showlegend: false,
        hovermode: "x unified",
        hoverlabel: { bgcolor: "#242d3c", font: { color: "#f4f6fb" } },
        margin: { l: 65, r: 24, b: 46, t: 22 },
        font: { family: "system-ui", size: 12, color: muted },
        plot_bgcolor: "#191f2a",
        paper_bgcolor: "#191f2a",
        uirevision: String(state.episode),
        xaxis: {
          ...axis,
          title: { text: "Completed steps", standoff: 7 },
          nticks: 11,
          dtick: path.length < 10 ? 1 : undefined,
          range: path.length ? undefined : [0, 1],
        },
        yaxis: { ...axis, title: { text: "Forecasted return", standoff: 5 }, rangemode: "normal", range, autorange: !range },
      },
      { responsive: true, displayModeBar: false, displaylogo: false },
    );
  } finally {
    drawing = false;
  }
}
// Keep the expensive Plotly layout off the control and frame path.
window.setInterval(plot, 250);

function send(c: Command) {
  if (socket?.readyState !== WebSocket.OPEN) return;
  if (c.op === "pin") {
    const old = pending.findIndex((p) => p.op === "pin" && p.index === c.index);
    if (0 <= old) pending.splice(old, 1);
  }
  pending.push(c);
  schedule();
}

function schedule() {
  clearTimeout(timer);
  if (busy || socket?.readyState !== WebSocket.OPEN || el("player").hidden || document.hidden) return;
  const now = performance.now();
  if (pending.length === 0 && (rate === 0 || now < nextAt)) {
    timer = window.setTimeout(
      () => (rate === 0 ? send({ op: "poll" }) : schedule()),
      rate === 0 ? 500 : Math.ceil(nextAt - now),
    );
    return;
  }
  let c: Command = pending.shift() ?? step(override() ?? tap);
  if (c.op === "step") {
    tap = null;
    if (state?.done) c = reset();
    // A slow frame can borrow the next frame's slack, never build a backlog.
    if (rate !== 0) nextAt = Math.max(now, (nextAt || now) + 1000 / rate);
  }
  busy = true;
  sent = now;
  socket.send(JSON.stringify({ ...c, preview: field("preview").checked }));
}

function step(action: number | null): Command {
  return { op: "step", override: action, recording: field("record").value };
}
function reset(): Command {
  return { op: "reset", remember: field("remember").checked };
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
    savedRate = info.fps;
    rate = el("player").hidden || document.hidden ? 0 : info.rate === "inf" ? Infinity : info.rate;
    if (0 < rate && rate !== Infinity) savedRate = rate;
    bindings = new Map(Object.entries(info.keys).map(([k, a]) => [k.toLowerCase().replaceAll(" ", ""), a]));
    text("game", info.env.split(":").at(-1)!);
    el("game").title = info.env;
    dial.value = -1;
    autoGap = true;
    text("discount", "γ " + info.gamma);
    field("record").value = info.recording;
    field("remember").checked = false;
    field("remember").parentElement!.title =
      info.observationBytes + " bytes per observation · applies on reset";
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
  if (!state || s.episode !== state.episode) {
    moves = [];
    review = undefined;
    dirty = true;
  }
  if (review && state && (s.mode !== state.mode || s.z.some((v, i) => state?.z[i] !== v))) {
    review = undefined;
    dirty = true;
  }
  if (!moves.length && (state?.q?.length ? Math.max(...state.q) : null) !==
      (s.q?.length ? Math.max(...s.q) : null)) dirty = true;
  state = s;
  if (s.move) {
    moves.push(s.move);
    if (s.done && s.retained) updateRate(0);
    review = undefined;
    dirty = true;
  }
  if (s.review) {
    review = reevaluate(moves, s.review, s.version, s.z);
    dirty = true;
  }
  text("version", "Policy v" + s.version);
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

function clearInput() {
  held.clear();
  binding = null;
  tap = null;
  pending.length = 0;
  if (state) {
    actions();
    updateRate(0);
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
    text("connect", "Connect");
  };
}

function toggle() {
  updateRate(rate === 0 ? savedRate : 0);
}
function turbo() {
  updateRate(rate === Infinity ? savedRate : Infinity);
}
el("connect").onclick = connect;
el("play").onclick = toggle;
el("turbo").onclick = turbo;
el("single").onclick = () => {
  updateRate(0);
  send(step(override()));
};
el("reset").onclick = () => {
  clearInput();
  send(reset());
};
el("review").onclick = () => {
  if (review) {
    review = undefined;
    dirty = true;
    metrics();
    controls();
  } else if (state?.retained) send({ op: "review" });
};
el("preview").onchange = () => send({ op: "poll" });
el("record").onchange = controls;
field("fps").onchange = () => {
  if (field("fps").checkValidity()) updateRate(field("fps").valueAsNumber);
  else controls();
};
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
  if (!active() || e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey || e.repeat) return;
  const key = e.key.toLowerCase();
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
  else if (key === "enter") send(step(override()));
  else if (key === "f3") {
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
    if (rate !== 0) tap = action;
    else if (action !== null) send(step(action));
  } else return;
  e.preventDefault();
});
window.addEventListener("keyup", (e) => {
  if (held.delete(e.key.toLowerCase())) actions();
});
window.addEventListener("blur", clearInput);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearInput();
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
    dirty = true;
    schedule();
  }
}
