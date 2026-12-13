<script lang="ts">
  import { decimalTicks } from "@qbar/qbar";
  import RefreshCw from "@lucide/svelte/icons/refresh-cw";
  import Actions from "./Actions.svelte";
  import PositiveDial from "./PositiveDial.svelte";
  import { normalQuantile } from "./normal";
  import { format, type Playback, type State } from "./playback.svelte";
  import type { Move } from "./trajectory";

  let { player, snapshot, last }: { player: Playback; snapshot: State; last?: Move } = $props();

  // qbar 0.4.1's duration scale overflows at the finite upper endpoint.
  // Decimal ticks keep the full range and the scheduler uses milliseconds.
  const duration = (ms: number) => (ms < 1000 ? format(ms) + "ms" : format(ms / 1000) + "s");

  function changePolicy(select: HTMLSelectElement) {
    player.setPolicy(select.value);
    select.blur();
  }

  function changeDevice(select: HTMLSelectElement) {
    player.send({ op: "device", device: select.value });
    select.blur();
  }

  function pin(index: number, value?: number) {
    if (value !== undefined && Number.isFinite(value)) player.send({ op: "pin", index, value });
  }
</script>

<section class="agent pad" aria-label="Agent">
  <div class="policy">
    <div class="policy-head">
      <div class="flex">
        <h2>Policy</h2>
        <span id="version" class="meta">v{snapshot.version}</span>
      </div>
      <div id="policy-controls" class="flex" hidden={!player.info.renderMode}>
        <select
          id="policy"
          aria-label="Policy refresh"
          title="Policy refresh"
          value={player.policy}
          onchange={(e) => changePolicy(e.currentTarget)}
        >
          <option value="timed">Timed</option>
          <option value="step">Each step</option>
          <option value="episode">Each reset</option>
          <option value="manual">Manual</option>
        </select>
        <button
          id="refresh"
          aria-label="Refresh policy"
          title="Refresh policy now"
          onclick={() => player.send({ op: "refresh" })}><RefreshCw /></button
        >
      </div>
      <span class="meta" id="discount">γ {player.info.gamma}</span>
      {#if player.info.devices}
        <select
          aria-label="Inference device"
          title="Inference device · F3"
          id="device"
          disabled={player.info.devices.length === 1}
          value={snapshot.device}
          onchange={(e) => changeDevice(e.currentTarget)}
        >
          {#each player.info.devices as device}
            <option value={device}>{device.toUpperCase()}</option>
          {/each}
        </select>
      {/if}
    </div>
    {#if player.info.renderMode && player.policy === "timed"}
      <PositiveDial
        id="interval"
        label="Policy refresh interval"
        title="Refresh interval · Double-click or Home to reset"
        value={player.interval}
        reset={player.defaultInterval}
        change={(value) => player.setInterval(value)}
        format={duration}
      />
    {/if}
  </div>
  <div class="rule">
    <div class="spread">
      <h2>Latent z</h2>
      <div class="flex" id="modes">
        {#each ["episode", "step", "constant"] as mode}
          <button
            data-mode={mode}
            aria-pressed={mode === snapshot.mode}
            onclick={() => player.send({ op: "mode", mode })}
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
          value={player.latent(index, z)}
          oninput={(e) => pin(index, e.currentTarget.value)}
        ></q-slider>
      {/each}
    </div>
  </div>
  <Actions {player} {snapshot} {last} />
</section>
