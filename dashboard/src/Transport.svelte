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

  function position(rate: number) {
    return -Math.expm1(-Math.LN2 * (rate / player.prefs.rate)) * 100 + "%";
  }

  function resetRate() {
    player.change({ rate: player.info.fps });
  }

  function changeLimit(input: HTMLInputElement) {
    if (!input.reportValidity()) {
      input.value = String(snapshot.limit ?? "");
      return;
    }
    player.change({ limit: input.value === "" ? null : input.valueAsNumber });
  }
</script>

<div class="transport">
  <div class="buttons">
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
      id="single"
      aria-label="Step"
      title="Step · Tap or hold Enter or an action key"
      disabled={player.stopped}
      onclick={() => player.single()}><StepForward /></button
    >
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
      id="pause-blur"
      aria-pressed={player.prefs.pauseBlur}
      aria-label="Pause on blur"
      title="Pause on blur"
      onclick={() => player.change({ pauseBlur: !player.prefs.pauseBlur })}><MonitorPause /></button
    >
    <button
      class="toggle"
      id="auto-reset"
      aria-pressed={player.prefs.autoReset}
      aria-label="Auto-reset"
      title="Auto-reset after termination or truncation"
      onclick={() => player.change({ autoReset: !player.prefs.autoReset })}><Repeat2 /></button
    >
  </div>
  <div class="flex playback-options">
    <label title="Maximum video frames per second during continuous play">
      Video FPS
      <!-- TODO: Does FPS need to be an integer? Why isn't FPS a dial? -->
      <!-- TODO: Does it need to be separated from UPS? -->
      <input
        id="video-fps"
        type="number"
        step="any"
        min="0"
        required
        value={player.prefs.videoFps}
        onchange={(e) => {
          const field = e.currentTarget;
          if (field.checkValidity() && 0 < field.valueAsNumber)
            player.change({ videoFps: field.valueAsNumber });
          else field.value = String(player.prefs.videoFps);
        }}
      />
    </label>
    <label>
      Record
      <select
        id="record"
        class:active={player.prefs.recording !== "off"}
        value={player.prefs.recording}
        onchange={(e) => player.change({ recording: e.currentTarget.value as "off" | "all" | "overrides" })}
      >
        <option value="off">Off</option>
        <option value="all">All</option>
        <option value="overrides">Overrides</option>
      </select>
    </label>
  </div>
</div>
<span id="delivery" role="status"
  >{snapshot.dropped ? snapshot.dropped + " recording steps dropped" : ""}</span
>
<div class="rate-label">
  <span>Simulation</span>
  <span>{player.mode === "turbo" ? "Uncapped" : format(player.prefs.rate) + " steps/s"}</span>
</div>
<div
  class="speed"
  role="group"
  title="Steps per second · Drag to adjust · Double-click or Home to reset&#10;Gold triangle · Default&#10;Purple dot · Last render only"
  ondblclick={resetRate}
>
  <PositiveDial
    id="fps"
    label="Simulation steps per second"
    value={player.prefs.rate}
    reset={resetRate}
    change={(rate) => player.change({ rate })}
  />
  <i id="native-fps" style:left={position(player.info.fps)}></i>
  {#if renderMs !== undefined}<i id="render-fps" style:left={position(1000 / renderMs)}></i>{/if}
</div>
{#if snapshot.limit != null}
  <progress id="episode-progress" aria-label="Episode progress" max={snapshot.limit} value={snapshot.step}
  ></progress>
{:else}
  <hr />
{/if}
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
