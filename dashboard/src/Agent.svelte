<script lang="ts">
  import { decimalTicks } from "@qbar/qbar";
  import RefreshCw from "@lucide/svelte/icons/refresh-cw";
  import { tick } from "svelte";
  import Actions from "./Actions.svelte";
  import PositiveDial from "./PositiveDial.svelte";
  import { normalQuantile } from "./normal";
  import { format, type Playback, type State } from "./playback.svelte";
  import type { Move } from "./trajectory";

  let { player, snapshot, last }: { player: Playback; snapshot: State; last?: Move } = $props();

  // qbar 0.4.1's duration scale overflows at the finite upper endpoint.
  // Decimal ticks keep the full range and the scheduler uses milliseconds.
  const duration = (ms: number) => (ms < 1000 ? format(ms) + "ms" : format(ms / 1000) + "s");

  function toggleTimed() {
    player.change({ timed: !player.prefs.timed });
  }

  async function intervalKey(e: KeyboardEvent & { currentTarget: HTMLDivElement }) {
    if (e.key !== " " && e.key !== "Enter") return;
    e.preventDefault();
    if (e.repeat) return;
    const control = e.currentTarget;
    toggleTimed();
    // The disabled dial leaves the tab order. Keep focus on the active control.
    await tick();
    if (player.prefs.timed) control.querySelector<HTMLElement>("q-dial")!.focus();
    else control.focus();
  }

  function changeSteps(field: HTMLInputElement) {
    if (field.checkValidity()) player.change({ steps: field.valueAsNumber });
    else field.value = String(player.prefs.steps);
  }
</script>

<section class="agent pad" aria-label="Agent">
  <div class="policy">
    <div class="policy-head">
      <div class="flex">
        <h2>Policy</h2>
        <button
          id="refresh"
          aria-label="Refresh policy"
          title="Refresh policy now"
          onclick={() => player.send({ op: "refresh" })}><RefreshCw /></button
        >
        <span id="version" class="meta">v{snapshot.version}</span>
      </div>
      <span class="meta" id="discount">γ {player.info.gamma}</span>
      <select
        aria-label="Inference device"
        title="Inference device · F3"
        id="device"
        disabled={player.info.devices.length === 1}
        value={player.prefs.device}
        onchange={(e) => {
          player.change({ device: e.currentTarget.value });
          e.currentTarget.blur();
        }}
      >
        {#each player.info.devices as device}
          <option value={device}>{device.toUpperCase()}</option>
        {/each}
      </select>
    </div>
    <div id="policy-controls" class="flex">
      <span class="meta">Refresh</span>
      <button
        class="toggle"
        id="refresh-episode"
        aria-pressed={player.prefs.refreshEpisode}
        onclick={() => player.change({ refreshEpisode: !player.prefs.refreshEpisode })}>On reset</button
      >
      <button
        class="toggle"
        id="refresh-steps"
        aria-pressed={player.prefs.periodic}
        onclick={() => player.change({ periodic: !player.prefs.periodic })}>By step</button
      >
      {#if player.prefs.periodic}
        <label title="Steps per policy refresh">
          Every
          <input
            id="step-interval"
            aria-label="Steps per policy refresh"
            type="number"
            min="1"
            step="1"
            max={Number.MAX_SAFE_INTEGER}
            required
            value={player.prefs.steps}
            onchange={(e) => changeSteps(e.currentTarget)}
          />
          {player.prefs.steps === 1 ? "step" : "steps"}
        </label>
      {/if}
    </div>
    <!-- svelte-ignore a11y_no_noninteractive_tabindex (Only the button gets a tab stop, never the group.) -->
    <div
      class="interval"
      role={player.prefs.timed ? "group" : "button"}
      tabindex={player.prefs.timed ? undefined : 0}
      aria-label={player.prefs.timed ? "Timed policy refresh" : "Enable timed policy refresh"}
      aria-keyshortcuts="Space Enter"
      title={player.prefs.timed
        ? "Refresh interval · Drag to adjust · Home to reset · Double-click or press Space to disable"
        : "Timed refresh off · Double-click or press Space to enable"}
      ondblclick={toggleTimed}
      onkeydown={intervalKey}
    >
      <PositiveDial
        id="interval"
        label="Policy refresh interval"
        value={player.prefs.interval}
        disabled={!player.prefs.timed}
        reset={() => player.change({ interval: 1000 })}
        change={(value) => player.change({ interval: Math.max(1, value) })}
        format={duration}
      />
    </div>
  </div>
  <div class="rule">
    <div class="spread">
      <h2>Latent z</h2>
      <div class="flex" id="modes">
        {#each ["episode", "step", "constant"] as const as mode}
          <button
            data-mode={mode}
            aria-pressed={mode === snapshot.mode}
            onclick={() => player.chooseLatent(mode)}
          >
            {mode[0].toUpperCase() + mode.slice(1)}
          </button>
        {/each}
      </div>
    </div>
    <div id="latents">
      {#each snapshot.z as z, index}
        <q-slider
          aria-label={"Latent " + (index + 1)}
          title={"z" + (snapshot.z.length === 1 ? "" : index + 1) + " · " + z.toFixed(4)}
          orientation="horizontal"
          quantile={normalQuantile}
          scale={decimalTicks()}
          value={Array.isArray(player.prefs.latent) ? player.prefs.latent[index] : z}
          oninput={(e) => player.pin(index, e.currentTarget.value)}
        ></q-slider>
      {/each}
    </div>
  </div>
  <Actions {player} {snapshot} {last} />
</section>
