import { SvelteMap, SvelteSet } from "svelte/reactivity";
import type { Move } from "./trajectory";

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
export interface State {
  device: string;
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
  error: string | null;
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

export function format(n: number | null) {
  if (n === null) return "—";
  const label = String(+n.toPrecision(6));
  return label.length <= 10 ? label : n.toExponential(4);
}

interface Options {
  preview: boolean;
  pauseBlur: boolean;
  autoReset: boolean;
}

// One connection owns one command queue. Don't advance until the previous
// response has been decoded and its frame drawn.
export class Playback {
  state = $state.raw<State>();
  mode: RenderMode | "hold";
  fps: number;
  vsync: boolean;
  recording: string;
  remember = $state(false);
  policy = $state("timed");
  interval: number;
  binding = $state<number | null>(null);
  readonly bindings = new SvelteMap<string, number>();
  private readonly held = new SvelteSet<string>();
  private tap: number | null = null;
  private readonly pending: Command[] = [];
  private nextAt = 0;
  private nextPolicy = Infinity;
  private timer?: number;
  private animation?: number;
  sent?: number;

  constructor(
    private readonly socket: WebSocket,
    readonly info: Welcome,
    readonly options: Options,
    private readonly visible: () => boolean,
  ) {
    this.fps = $state(info.rate);
    this.vsync = $state(info.vsync);
    this.mode = $state(visible() && !document.hidden ? (info.renderMode ?? "play") : "paused");
    this.recording = $state(info.recording);
    for (const [key, action] of Object.entries(info.keys))
      this.bindings.set(key.toLowerCase().replaceAll(" ", ""), action);
    this.interval = $state(this.defaultInterval);
    this.schedulePolicy(performance.now());
    this.send({ op: "poll" });
  }

  get defaultInterval() {
    return 1000 * (this.info.refreshSeconds ?? 1);
  }

  get stopped() {
    return !!this.state?.done && !this.options.autoReset;
  }

  override = $derived.by(() => {
    let match: number | null = null,
      length = 0;
    for (const [chord, action] of this.bindings) {
      const keys = chord.split("+");
      if (length < keys.length && keys.every((k) => this.held.has(k))) {
        length = keys.length;
        match = action;
      }
    }
    return match;
  });

  setMode(mode: typeof this.mode) {
    this.mode = this.stopped ? "paused" : mode;
    if (this.mode === "paused") this.tap = null;
    this.nextAt = 0;
    this.schedule();
  }

  toggle() {
    this.setMode(this.mode === "paused" ? "play" : "paused");
  }

  turbo() {
    this.setMode(this.mode === "turbo" ? "play" : "turbo");
  }

  setFps(fps: number) {
    this.fps = fps;
    this.nextAt = 0;
    this.schedule();
  }

  toggleSync() {
    this.vsync = !this.vsync;
    this.schedule();
  }

  toggleReset() {
    this.options.autoReset = !this.options.autoReset;
    if (this.state?.done) this.setMode("paused");
  }

  togglePreview() {
    this.options.preview = !this.options.preview;
    this.send({ op: "poll" });
  }

  setPolicy(policy: string) {
    this.policy = policy;
    this.schedulePolicy(performance.now());
    this.send({ op: policy === "timed" ? "refresh" : "poll" });
  }

  setInterval(ms: number) {
    this.interval = ms;
    this.schedulePolicy(performance.now());
    this.schedule();
  }

  private schedulePolicy(now: number) {
    this.nextPolicy = this.policy === "timed" ? now + this.interval : Infinity;
  }

  private step(override: number | null): Command {
    return { op: "step", override, recording: this.recording };
  }

  single() {
    this.setMode("paused");
    this.send(this.step(this.override));
  }

  reset() {
    this.clearInput();
    this.send({ op: "reset", remember: this.remember });
  }

  // Keep a dragged thumb ahead of older responses still in flight.
  latent(index: number, value: number) {
    const pin = this.pending.find((p) => p.op === "pin" && p.index === index);
    return pin?.op === "pin" ? pin.value : value;
  }

  send(command: Command) {
    if (this.socket.readyState !== WebSocket.OPEN) return;
    if (command.op === "pin") {
      const old = this.pending.findIndex((p) => p.op === "pin" && p.index === command.index);
      if (0 <= old) this.pending.splice(old, 1);
    }
    this.pending.push(command);
    this.schedule();
  }

  receive(state: State) {
    this.state = state;
    if (state.move && this.stopped) {
      this.held.delete("enter");
      this.setMode("paused");
    }
    this.sent = undefined;
    this.schedule();
  }

  cancel() {
    clearTimeout(this.timer);
    if (this.animation !== undefined) cancelAnimationFrame(this.animation);
    this.animation = undefined;
  }

  schedule(frameTime?: number) {
    this.cancel();
    if (
      this.sent !== undefined ||
      this.socket.readyState !== WebSocket.OPEN ||
      !this.visible() ||
      document.hidden
    )
      return;
    const now = performance.now();
    const due = this.mode !== "paused" && this.nextAt <= (frameTime ?? now);
    let command = this.pending.shift();
    if (!command && due && (!this.vsync || frameTime !== undefined))
      command = this.step(this.override ?? this.tap);
    if (!command && this.nextPolicy <= now) command = { op: "poll" };
    if (!command) {
      if (this.mode !== "paused" && this.vsync)
        this.animation = requestAnimationFrame((t) => this.schedule(t));
      else {
        const wake = Math.min(this.mode === "paused" ? Infinity : this.nextAt, this.nextPolicy);
        // Browser timeout delays are signed 32-bit milliseconds.
        if (Number.isFinite(wake))
          this.timer = window.setTimeout(() => this.schedule(), Math.min(2 ** 31 - 1, Math.ceil(wake - now)));
      }
      return;
    }
    if (command.op === "step") {
      this.tap = null;
      if (this.state?.done) {
        if (this.stopped) return this.setMode("paused");
        command = { op: "reset", remember: this.remember };
      }
      if (this.mode !== "paused") {
        const t = frameTime ?? now;
        this.nextAt = this.mode === "turbo" ? 0 : Math.max(t, (this.nextAt || t) + 1000 / this.fps);
      }
    }
    let update = this.policy === "timed" ? "live" : "hold";
    if (command.op !== "review") {
      if (
        command.op === "refresh" ||
        // TODO: episode should be a toggle independent of the periodic reload.
        (command.op === "reset" && ["episode", "step"].includes(this.policy)) ||
        (command.op === "step" && this.policy === "step")
      )
        update = "refresh";
      else if (this.nextPolicy <= now) update = this.mode === "paused" ? "refresh" : "prefetch";
      if (update === "prefetch" || update === "refresh") this.schedulePolicy(now);
    }
    this.sent = now;
    this.socket.send(
      JSON.stringify({
        ...command,
        op: command.op === "refresh" ? "poll" : command.op,
        policy: this.info.renderMode ? update : undefined,
        preview: this.options.preview,
      }),
    );
  }

  clearInput(pausePlayback = true) {
    this.held.clear();
    this.binding = null;
    this.tap = null;
    if (pausePlayback) this.pending.length = 0;
    if (pausePlayback || this.mode === "hold") this.setMode("paused");
  }

  keydown(e: KeyboardEvent) {
    if (
      !this.state ||
      this.socket.readyState !== WebSocket.OPEN ||
      !this.visible() ||
      e.defaultPrevented ||
      e.ctrlKey ||
      e.altKey ||
      e.metaKey
    )
      return;
    const key = e.key.toLowerCase();
    if (e.repeat) {
      if (key === "enter" && this.held.has(key)) {
        e.preventDefault();
        if (this.mode === "paused") this.setMode("hold");
      }
      return;
    }
    if (this.binding !== null) {
      e.preventDefault();
      if (!["escape", " ", "enter", "f1", "f2", "f3", "f4", "+"].includes(key)) {
        for (const [chord, i] of this.bindings) if (i === this.binding) this.bindings.delete(chord);
        if (key !== "backspace") this.bindings.set(key, this.binding);
      }
      this.binding = null;
      return;
    }
    const target = e.target;
    if (
      (target instanceof HTMLInputElement && target.type === "number") ||
      target instanceof HTMLSelectElement
    ) {
      if (key === "escape" && target instanceof HTMLInputElement)
        target.value = String(this.state.limit ?? "");
      if (key === "enter" || key === "escape") target.blur();
      return;
    }
    if (
      (target instanceof HTMLInputElement || target instanceof HTMLButtonElement) &&
      (key === " " || key === "enter") &&
      target.matches(":focus-visible")
    )
      return;
    if (key === " ") this.toggle();
    else if (key === "enter") {
      if (this.mode === "paused" && !this.stopped) {
        this.held.add(key);
        this.send(this.step(this.override));
      }
    } else if (key === "f3") {
      const devices = this.info.devices;
      if (devices && 1 < devices.length) {
        const index = devices.indexOf(this.state.device);
        this.send({ op: "device", device: devices[(index + 1) % devices.length] });
      }
    } else if (key === "f4") this.turbo();
    else if (key === "f1" || key === "f2") {
      const recording = key === "f1" ? "all" : "overrides";
      this.recording = this.recording === recording ? "off" : recording;
    } else if ([...this.bindings.keys()].some((chord) => chord.split("+").includes(key))) {
      this.held.add(key);
      if (this.mode !== "paused") this.tap = this.override;
      else if (this.override !== null && !this.held.has("enter") && !this.stopped)
        this.send(this.step(this.override));
    } else return;
    e.preventDefault();
  }

  keyup(e: KeyboardEvent) {
    const key = e.key.toLowerCase();
    this.held.delete(key);
    if (key === "enter" && this.mode === "hold") this.setMode("paused");
  }
}
