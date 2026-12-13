<script lang="ts">
  import { decimalTicks } from "@qbar/qbar";
  import Bot from "@lucide/svelte/icons/bot";
  import User from "@lucide/svelte/icons/user";
  import { format, type Playback, type State } from "./playback.svelte";
  import { maximum, residual, type Move } from "./trajectory";

  let { player, snapshot, last }: { player: Playback; snapshot: State; last?: Move } = $props();
  let q = $derived(snapshot.q);
  let agent = $derived(q ? maximum(q) : null);
  let gaps = $derived.by(() => {
    if (!q || agent === null) return [];
    const best = q[agent];
    return q.map((value) => best - value);
  });
  let width = $state(0);
  let median = $state<number>();
  let center = $derived(player.prefs.gap === null ? (median ?? -1) : -player.prefs.gap);

  // Start at the median non-zero gap of the first separated predictions.
  $effect(() => {
    if (median !== undefined) return;
    const positive = gaps.filter((gap) => 0 < gap).sort((a, b) => a - b);
    if (!positive.length) return;
    const mid = (positive.length - 1) / 2;
    median = -(positive[Math.floor(mid)] + positive[Math.ceil(mid)]) / 2;
  });

  // Signed Q - max Q increases to the right. Both drag endpoints must
  // be finite and strictly negative.
  const track = (value: number) => (p: number) =>
    -value * Math.log2(Math.max(Number.EPSILON, Math.min(1 - Number.EPSILON, p)));

  function rescale(value: number) {
    // No float32 action values can differ outside this interval.
    player.change({ gap: Math.max(2 ** -149, Math.min(2 ** 129, -value)) });
  }

  function color(i: number) {
    return i === player.override ? "var(--mint)" : i === agent ? "var(--gold)" : "var(--grey)";
  }

  // Stagger the labels without moving the dots or obscuring the ticks.
  let pins = $derived.by(() => {
    const pins = gaps
      .map((gap, i) => ({
        i,
        p: 2 ** (gap / center),
        raised: false,
        crowded: false,
        shift: 0,
      }))
      .sort((a, b) => a.p - b.p);
    const rows = pins.some((pin, i) => i && (pin.p - pins[i - 1].p) * width < 31) ? 2 : 1;
    for (let side = 0; side < rows; side++) {
      const row = pins.filter((_, i) => i % rows === side);
      let next = 0;
      for (const [i, pin] of row.entries()) {
        const pos = pin.p * width;
        const x = Math.max(next, Math.min(pos, width - 31 * (row.length - i - 1)));
        pin.raised = !!side;
        pin.shift = x - pos;
        pin.crowded = width < x;
        next = x + 31;
      }
    }
    return pins;
  });
</script>

{#snippet picks(bot: number | null, human: number | null)}
  {#if bot !== null}
    <span style:color={bot === human ? "var(--mint)" : "var(--gold)"}><Bot aria-label="Agent" />{bot}</span>
  {/if}
  {#if human !== null}
    <span style:color="var(--mint)"><User aria-label="Human" />{human}</span>
  {/if}
{/snippet}

<div class="rule">
  <div class="spread">
    <div class="flex">
      <h2>Actions</h2>
      <div class="flex" id="picks">{@render picks(agent, player.override)}</div>
    </div>
    <button
      class="toggle"
      id="preview"
      aria-pressed={player.prefs.preview}
      title="Disable to skip inference during human steps"
      onclick={() => player.change({ preview: !player.prefs.preview })}>Live Q</button
    >
  </div>
  <div class="spectrum">
    <q-dial
      id="gap"
      orientation="horizontal"
      aria-label="Action gap at the center"
      title="Drag to rescale action gaps"
      {track}
      scale={decimalTicks()}
      format={(value) => format(-value)}
      value={center}
      oninput={(e) => rescale(e.currentTarget.value!)}
    ></q-dial>
    <div id="dots" bind:clientWidth={width}>
      {#each pins as pin (pin.i)}
        <div
          class="pin"
          class:raised={pin.raised}
          class:crowded={pin.crowded}
          style:color={color(pin.i)}
          style:--tint={color(pin.i)}
          style:z-index={pin.i === player.override ? 2 : pin.i === agent ? 1 : 0}
          style:left={pin.p * 100 + "%"}
          style:--shift={pin.shift + "px"}
        >
          <b>{pin.i}</b><i></i>
        </div>
      {:else}
        {snapshot.done ? "Episode complete" : "Preview off"}
      {/each}
    </div>
  </div>
  <div id="actions" class="flex">
    {#each { length: player.info.actions } as _, i}
      {@const key = Object.entries(player.prefs.keys).find(([, action]) => action === i)?.[0]}
      <button
        onclick={() => player.rebind(i)}
        style:color={color(i)}
        title={q
          ? "Q " + format(q[i]) + " · Gap " + format(gaps[i]) + " · Click to bind a key or chord"
          : "Change binding for action " + i}
      >
        {player.binding === i ? "Press key…" : i + " · " + (key?.toUpperCase() ?? "Bind")}
      </button>
    {/each}
  </div>
</div>
<div class="metrics rule">
  <div class="metric">
    <span class="label">Last action</span>
    <output
      id="prior"
      title={last ? "Reward " + format(last.reward) + " · Q " + format(last.estimate?.q ?? null) : ""}
    >
      {#if last}{@render picks(last.estimate?.agent ?? null, last.override)}{:else}—{/if}
    </output>
  </div>
  <div class="metric">
    <span class="label">TD residual</span>
    <output id="td">{format(last ? residual(last, player.info.gamma) : null)}</output>
  </div>
  <div class="metric">
    <span class="label">Action gap</span>
    <output id="action-gap">{format(last?.estimate?.gap ?? null)}</output>
  </div>
</div>
