<script lang="ts">
  import FastForward from "@lucide/svelte/icons/fast-forward";
  import MonitorPause from "@lucide/svelte/icons/monitor-pause";
  import Pause from "@lucide/svelte/icons/pause";
  import Play from "@lucide/svelte/icons/play";
  import Repeat2 from "@lucide/svelte/icons/repeat-2";
  import RotateCcw from "@lucide/svelte/icons/rotate-ccw";
  import StepForward from "@lucide/svelte/icons/step-forward";
  import { format, type Playback, type State } from "./playback.svelte";
  import PositiveDial from "./PositiveDial.svelte";

  let { player, snapshot, renderMs }: { player: Playback; snapshot: State; renderMs?: number } = $props();
  let label = $derived(player.mode === "paused" ? "Play" : "Pause");
  let limitTitle = $derived(
    "Truncate on the next step at or beyond this limit. Clear to restore " +
      (player.info.defaultLimit == null ? "no limit" : player.info.defaultLimit + " steps"),
  );

  function position(rate: number, center: number) {
    return -Math.expm1(-Math.LN2 * (rate / center)) * 100 + "%";
  }

  function changeLimit(input: HTMLInputElement) {
    if (!input.reportValidity()) {
      input.value = String(snapshot.limit ?? "");
      return;
    }
    player.change({ limit: input.value === "" ? null : input.valueAsNumber });
  }
</script>

{#snippet rateDial(
  id: string,
  label: string,
  value: number,
  change: (rate: number) => void,
  renderTime?: number,
)}
  {@const reset = () => change(player.info.fps)}
  <div
    class="speed"
    role="group"
    title={label +
      " · Drag to adjust · Double-click or Home to reset\nGold triangle · Default" +
      (renderTime === undefined ? "" : "\nPurple dot · Last render only")}
    ondblclick={reset}
  >
    <PositiveDial {id} {label} {value} {change} {reset} />
    <i class="native-rate" style:left={position(player.info.fps, value)}></i>
    {#if renderTime !== undefined}
      <i id="render-fps" style:left={position(1000 / renderTime, value)}></i>
    {/if}
  </div>
{/snippet}

<div class="transport">
  <div class="buttons">
    <!-- TODO: We can probably use the video playback as the state of playing and replace this button with clicking on the video. -->
    <!-- TODO: Why would disabling auto-reset disable the play? -->
    <button
      id="play"
      aria-label={label}
      title={label + " · Space"}
      disabled={player.stopped || (player.mode === "paused" && player.video !== "ready")}
      onclick={() => player.toggle()}
    >
      {#if player.mode === "paused"}<Play />{:else}<Pause />{/if}
    </button>
    <button
      id="turbo"
      aria-label="Uncapped"
      title="Uncapped · F4"
      aria-pressed={player.mode === "turbo"}
      disabled={player.stopped || player.video !== "ready"}
      onclick={() => player.turbo()}><FastForward /></button
    >
    <button id="reset" aria-label="Reset" title="Reset episode" onclick={() => player.reset()}
      ><RotateCcw /></button
    >
    <button
      class="toggle"
      id="auto-reset"
      aria-pressed={player.prefs.autoReset}
      aria-label="Auto-reset"
      title="Auto-reset after termination or truncation"
      onclick={() => player.change({ autoReset: !player.prefs.autoReset })}><Repeat2 /></button
    >
    <button
      class="toggle"
      id="pause-blur"
      aria-pressed={player.prefs.pauseBlur}
      aria-label="Pause on blur"
      title="Pause on blur"
      onclick={() => player.change({ pauseBlur: !player.prefs.pauseBlur })}><MonitorPause /></button
    >
  </div>
  <select
    id="record"
    class:active={player.prefs.recording !== "off"}
    value={player.prefs.recording}
    onchange={(e) => player.change({ recording: e.currentTarget.value as "off" | "all" | "overrides" })}
  >
    <option value="off">Forget</option>
    <option value="overrides">Only Overrides</option>
    <option value="all">Remember All</option>
  </select>
</div>
<span id="delivery" role="status"
  >{snapshot.dropped ? snapshot.dropped + " recording steps dropped" : ""}</span
>
<div class="rates">
  <div>
    <div class="rate-label">
      <span>Simulation</span>
      <span>{player.mode === "turbo" ? "Uncapped" : format(player.prefs.rate) + " steps/s"}</span>
    </div>
    {@render rateDial("fps", "Simulation steps per second", player.prefs.rate, (rate) =>
      player.change({ rate }),
    )}
  </div>
  <div>
    <div class="rate-label">
      <span>Video</span>
      <span>{format(player.prefs.videoFps)} fps</span>
    </div>
    {@render rateDial(
      "video-fps",
      "Maximum video frames per second",
      player.prefs.videoFps,
      (videoFps) => player.change({ videoFps }),
      renderMs,
    )}
  </div>
</div>
<hr />
<div class="metrics">
  <div class="metric">
    <span class="label">Episode</span>
    <output id="episode">{snapshot.episode}</output>
  </div>
  <div class="metric">
    <span class="label">Step</span>
    <div class="steps">
      <output id="step">{snapshot.step}</output>
      <label id="limit-edit" hidden={snapshot.limit === undefined}>
        /
        <input
          id="limit"
          type="number"
          min="1"
          step="1"
          max={player.info.limitCeiling ?? Number.MAX_SAFE_INTEGER}
          aria-label="Episode step limit"
          placeholder="∞"
          title={limitTitle}
          value={snapshot.limit ?? ""}
          onchange={(e) => changeLimit(e.currentTarget)}
        />
      </label>
    </div>
  </div>
  <div class="metric">
    <span class="label">Return</span>
    <output id="score" title={String(snapshot.score)}>{format(snapshot.score)}</output>
  </div>
</div>
