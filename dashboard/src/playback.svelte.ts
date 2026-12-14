import { SvelteSet } from "svelte/reactivity";
import { bindingKey, preferences, settings, type Preferences, type Welcome } from "./preferences";
import type { Move } from "./trajectory";

type Mode = "paused" | "play" | "turbo" | "hold";
type Command =
  | { op: "configure"; settings: ReturnType<typeof settings> }
  | { op: "step"; action: number | null }
  | { op: "play" | "turbo" | "pause" | "refresh" | "reset" | "resample" | "review" };

export interface State {
  ack: Command["op"] | null;
  playback: "paused" | "play" | "turbo";
  history?: Move[];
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
export function format(n: number | null) {
  if (n === null) return "—";
  const label = String(+n.toPrecision(6));
  return label.length <= 10 ? label : n.toExponential(4);
}

export function sessionKey(url: string) {
  return "zoorkhaneh.player.session." + url;
}

export class Playback {
  state = $state.raw<State>();
  mode = $state<Mode>("paused");
  prefs: Preferences;
  video = $state<"connecting" | "ready" | "unavailable">("connecting");
  binding = $state<number | null>(null);
  private chord: string[] = [];
  private readonly held = new SvelteSet<string>();
  private readonly key: string;
  private readonly tab: string;
  private readonly pending: Command[] = [];
  private waiting?: Command["op"];
  private timer?: number;
  private animation?: number;
  private nextHold = 0;
  sent = 0;

  constructor(
    private readonly socket: WebSocket,
    readonly info: Welcome,
    private readonly visible: () => boolean,
  ) {
    this.key = ["zoorkhaneh.player.v1", socket.url, info.env, info.actions, info.latentDim].join("/");
    this.tab = sessionKey(socket.url);
    let restored: Partial<Preferences> = {};
    try {
      const saved =
        (info.resumed && sessionStorage.getItem(this.tab + ".prefs")) || localStorage.getItem(this.key);
      if (saved) restored = JSON.parse(saved) ?? {};
    } catch (e) {
      console.warn("Cannot restore player preferences", e);
    }
    this.prefs = $state(preferences(info, restored));
    try {
      sessionStorage.setItem(this.tab, info.token);
      sessionStorage.setItem(this.tab + ".prefs", JSON.stringify(this.prefs));
    } catch (e) {
      console.warn("Cannot save player session", e);
    }
    this.configure();
  }

  get live() {
    return this.mode === "play" || this.mode === "turbo";
  }

  get stopped() {
    return this.state?.playback === "paused" && this.state.done && !this.prefs.autoReset;
  }

  override = $derived.by(() => {
    let match: number | null = null,
      length = 0;
    for (const [chord, action] of Object.entries(this.prefs.keys)) {
      const keys = chord.split("+");
      if (length < keys.length && keys.every((k) => this.held.has(k))) {
        length = keys.length;
        match = action;
      }
    }
    return match;
  });

  private get stepHeld() {
    return this.held.has("enter") || this.override !== null;
  }

  change(patch: Partial<Preferences>) {
    Object.assign(this.prefs, patch);
    try {
      const json = JSON.stringify(this.prefs);
      localStorage.setItem(this.key, json);
      sessionStorage.setItem(this.tab + ".prefs", json);
    } catch (e) {
      console.warn("Cannot save player preferences", e);
    }
    if (Object.keys(patch).some((k) => !["pauseBlur", "keys", "gap"].includes(k))) this.configure();
    if (this.stopped) this.pause();
  }

  private configure() {
    if (this.pending.at(-1)?.op === "configure") this.pending.pop();
    this.send({ op: "configure", settings: settings(this.prefs) });
  }

  chooseLatent(mode: "episode" | "step" | "constant") {
    if (!this.state) return;
    if (mode === this.prefs.latent) this.send({ op: "resample" });
    else this.change({ latent: mode === "constant" ? this.state.z : mode });
  }

  pin(index: number, value: number | undefined) {
    if (value === undefined || !Number.isFinite(value) || !this.state) return;
    const latent = [...(Array.isArray(this.prefs.latent) ? this.prefs.latent : this.state.z)];
    latent[index] = Math.max(-10, Math.min(10, value));
    this.change({ latent });
  }

  send(command: Command) {
    this.pending.push(command);
    this.pump();
  }

  // Commands have ordered acknowledgements. Live updates and timed policy
  // notifications are unsolicited and must never release the next manual step.
  receive(state: State) {
    this.state = state;
    if (state.ack) {
      if (state.ack !== this.waiting) throw Error("Unexpected player acknowledgement");
      this.waiting = undefined;
    }
    if (this.stopped) {
      this.mode = "paused";
      this.held.clear();
    }
    if (state.ack) this.pump();
  }

  cancel() {
    clearTimeout(this.timer);
    if (this.animation !== undefined) cancelAnimationFrame(this.animation);
  }

  private pump() {
    if (this.waiting || this.socket.readyState !== WebSocket.OPEN) return;
    this.cancel();
    const command = this.pending.shift();
    if (command) {
      this.waiting = command.op;
      this.sent = performance.now();
      this.socket.send(JSON.stringify(command));
    } else if (this.mode === "hold") {
      // Hold-to-play uses the same reliable path as a single step. Wait for
      // the previous still to be drawn before requesting the next one.
      this.timer = window.setTimeout(
        () => {
          this.animation = requestAnimationFrame(() => {
            if (this.mode !== "hold" || this.waiting) return;
            this.nextHold = performance.now() + 1000 / this.prefs.rate;
            this.send({ op: "step", action: this.override });
          });
        },
        Math.min(2 ** 31 - 1, Math.max(0, this.nextHold - performance.now())),
      );
    }
  }

  private stream(mode: "play" | "turbo") {
    if (this.stopped || this.video !== "ready") return;
    this.mode = mode;
    this.send({ op: mode });
    this.transmitOverride();
  }

  pause() {
    const live = this.live;
    this.mode = "paused";
    this.cancel();
    for (let i = this.pending.length - 1; 0 <= i; i--)
      if (["play", "turbo", "step"].includes(this.pending[i].op)) this.pending.splice(i, 1);
    if (live) this.send({ op: "pause" });
  }

  toggle() {
    if (this.mode === "paused") this.stream("play");
    else this.clearInput();
  }

  turbo() {
    this.stream(this.mode === "turbo" ? "play" : "turbo");
  }

  single() {
    if (this.mode !== "paused") this.pause();
    if (!this.stopped) this.send({ op: "step", action: this.override });
  }

  reset() {
    this.clearInput();
    this.send({ op: "reset" });
  }

  private transmitOverride() {
    if (this.live && this.socket.readyState === WebSocket.OPEN)
      this.socket.send(JSON.stringify({ op: "override", action: this.override }));
  }

  clearInput(pausePlayback = true) {
    this.held.clear();
    this.binding = null;
    this.chord = [];
    if (this.live && this.socket.readyState === WebSocket.OPEN)
      this.socket.send(JSON.stringify({ op: "clear" }));
    if (pausePlayback || this.mode === "hold") this.pause();
  }

  rebind(i: number) {
    this.clearInput();
    this.binding = i;
  }

  private finishBinding(chord?: string) {
    if (this.binding !== null) {
      const keys = Object.fromEntries(Object.entries(this.prefs.keys).filter(([, i]) => i !== this.binding));
      if (chord) keys[chord] = this.binding;
      this.change({ keys });
    }
    this.binding = null;
    this.chord = [];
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
    const key = bindingKey(e);
    if (e.repeat) {
      if (this.held.has(key)) {
        e.preventDefault();
        if (this.mode === "paused" && !this.stopped && this.stepHeld) {
          this.mode = "hold";
          this.nextHold = 0;
          this.pump();
        }
      }
      return;
    }
    if (this.binding !== null) {
      e.preventDefault();
      if (key === "backspace") this.finishBinding();
      else if (["escape", " ", "enter", "f1", "f2", "f3", "f4", "+"].includes(key)) this.clearInput();
      else this.chord.push(key);
      return;
    }
    const target = e.target;
    if (
      (target instanceof HTMLInputElement && target.type === "number") ||
      target instanceof HTMLSelectElement
    ) {
      if (key === "escape" && target instanceof HTMLInputElement) {
        if (target.id === "limit") target.value = String(this.state.limit ?? "");
        if (target.id === "step-interval") target.value = String(this.prefs.steps);
        if (target.id === "video-fps") target.value = String(this.prefs.videoFps);
      }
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
      if (!this.live && !this.stopped) {
        this.held.add(key);
        if (this.mode === "paused") this.single();
      }
    } else if (key === "f3") {
      const devices = this.info.devices;
      if (1 < devices.length)
        this.change({ device: devices[(devices.indexOf(this.prefs.device) + 1) % devices.length] });
    } else if (key === "f4") this.turbo();
    else if (key === "f1" || key === "f2") {
      const recording = key === "f1" ? "all" : "overrides";
      this.change({ recording: this.prefs.recording === recording ? "off" : recording });
    } else if (Object.keys(this.prefs.keys).some((chord) => chord.split("+").includes(key))) {
      this.held.add(key);
      if (this.live) this.transmitOverride();
      else if (this.mode === "paused" && this.override !== null && !this.held.has("enter")) this.single();
    } else return;
    e.preventDefault();
  }

  keyup(e: KeyboardEvent) {
    const key = bindingKey(e);
    if (this.binding !== null && this.chord.includes(key)) this.finishBinding(this.chord.sort().join("+"));
    if (this.held.delete(key)) this.transmitOverride();
    if (this.mode === "hold" && !this.stepHeld) this.pause();
  }
}
