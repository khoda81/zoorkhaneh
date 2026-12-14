<script lang="ts">
  import { onMount } from "svelte";
  import Plotly from "plotly.js-basic-dist-min";
  import { DbConnection } from "./module_bindings";
  import type { TrainerState } from "./module_bindings/types";
  import { History, type Point, type Status } from "./history";
  import { dashboardEndpoints } from "./endpoints";

  let { visible }: { visible: boolean } = $props();

  const { uri, database, policy: download } = dashboardEndpoints(new URL(location.href));
  const history = new History();
  const fmt = (n: number | bigint | null | undefined) =>
    n == null ? "—" : n.toLocaleString("en-US", { maximumFractionDigits: 0 });
  const ms = (n: number | undefined) => (n === undefined ? "—" : Math.round(n) + " ms");

  let connection = $state.raw<DbConnection>();
  let row = $state.raw<Point>();
  let applied = $state.raw<TrainerState>();
  let target = $state<bigint>();
  let submitting = $state(false);
  let input = $state("");
  let message = $state("");
  let error = $state("");
  let ready = $derived(!!connection && target !== undefined && !submitting);
  let remaining = $derived(
    target !== undefined && row
      ? row.completedUpdates < target
        ? target - row.completedUpdates
        : 0n
      : undefined,
  );
  let progress = $derived(
    row && applied?.targetUpdates
      ? Math.min(100, (Number(row.completedUpdates) / Number(applied.targetUpdates)) * 100)
      : 0,
  );
  let health = $derived.by(() => {
    if (!connection) return error ? "Disconnected" : "Connecting…";
    if (!row || !applied) return "Waiting for trainer";
    return applied.targetUpdates <= row.completedUpdates
      ? "Last report: idle · connected"
      : "Last report: active · connected";
  });

  let lossChart: HTMLDivElement;
  let speedChart: HTMLDivElement;
  let replayChart: HTMLDivElement;
  let lastArrival: number | undefined;
  let lastPaint: number | undefined;
  let reportInterval = $state<number>();
  let arrivalInterval = $state<number>();
  let paintInterval = $state<number>();
  let renderDuration = $state<number>();
  let frame: number | undefined;
  let rendering = false;
  let dirty = false;

  function chart(element: HTMLDivElement, x: number[], y: (number | null)[], xTitle: string, yTitle: string) {
    const { width, height } = element.getBoundingClientRect();
    const axis = {
      gridcolor: "#34404f",
      zerolinecolor: "#566477",
      automargin: true,
      exponentformat: "none",
      autorange: true,
    };
    return Plotly.react(
      element,
      [
        {
          type: "scatter",
          x,
          y,
          mode: "lines",
          connectgaps: false,
          line: { color: "#59d5c6", width: 1.6 },
        },
      ],
      {
        width,
        height,
        paper_bgcolor: "#1b222c",
        plot_bgcolor: "#1b222c",
        font: { family: "system-ui, sans-serif", color: "#a3afbf", size: 11 },
        margin: { l: 65, r: 18, t: 22, b: 45 },
        uirevision: String(history.generation),
        hovermode: "closest",
        xaxis: { ...axis, title: { text: xTitle }, tickformat: ",.0f" },
        yaxis: { ...axis, title: { text: yTitle }, rangemode: "nonnegative" },
        annotations: y.some(Number.isFinite)
          ? []
          : [{ text: "Waiting for data", xref: "paper", yref: "paper", x: 0.5, y: 0.5, showarrow: false }],
      },
      { displaylogo: false },
    );
  }

  // Coalesce bursts into a browser frame without overlapping Plotly renders.
  function invalidate() {
    if (!visible || frame !== undefined) return;
    if (rendering) {
      dirty = true;
      return;
    }
    frame = requestAnimationFrame(async () => {
      frame = undefined;
      if (!visible) return;
      rendering = true;
      const started = performance.now();
      try {
        const points = history.points;
        const elapsed = points.map((p) => p.elapsed);
        await Promise.all([
          chart(
            lossChart,
            points.map((p) => Number(p.completedUpdates)),
            points.map((p) => p.loss ?? null),
            "Completed updates",
            "Loss",
          ),
          chart(
            speedChart,
            elapsed,
            points.map((p) => p.rate),
            "Trainer elapsed seconds",
            "Updates/s",
          ),
          chart(
            replayChart,
            elapsed,
            points.map((p) => Number(p.replaySize)),
            "Elapsed seconds",
            "Valid edges",
          ),
        ]);
        const now = performance.now();
        renderDuration = now - started;
        paintInterval = lastPaint === undefined ? undefined : now - lastPaint;
        lastPaint = now;
      } catch (e) {
        console.error("Training chart rendering failed", e);
        error = String(e);
      } finally {
        rendering = false;
        if (dirty) {
          dirty = false;
          invalidate();
        }
      }
    });
  }

  function receive(status?: Status) {
    if (status) {
      const previous = history.points.at(-1);
      const oldGeneration = history.generation;
      if (history.add(status)) {
        const now = performance.now();
        const restarted = oldGeneration !== history.generation;
        reportInterval =
          previous && !restarted
            ? Number(status.reportedAt.microsSinceUnixEpoch - previous.reportedAt.microsSinceUnixEpoch) / 1000
            : undefined;
        arrivalInterval = lastArrival === undefined || restarted ? undefined : now - lastArrival;
        lastArrival = now;
      }
    }
    row = status ? history.points.at(-1) : undefined;
    invalidate();
  }

  function fail(e: unknown) {
    connection = undefined;
    lastArrival = undefined;
    if (e != null) console.error("Training database connection failed", e);
    error = String(e ?? "Connection closed");
  }

  onMount(() => {
    const charts = [lossChart, speedChart, replayChart];
    const observer = new ResizeObserver(invalidate);
    for (const element of charts) observer.observe(element);

    const client = DbConnection.builder()
      .withUri(uri)
      .withDatabaseName(database)
      .withConfirmedReads(false)
      .withAutomaticReconnect()
      .onConnect((conn) => {
        const { trainerTelemetry, trainerState, trainerConfig } = conn.db;
        trainerTelemetry.onInsert((_ctx, value) => receive(value));
        trainerTelemetry.onUpdate((_ctx, _old, value) => receive(value));
        trainerTelemetry.onDelete(() => receive());
        trainerState.onInsert((_ctx, value) => (applied = value));
        trainerState.onUpdate((_ctx, _old, value) => (applied = value));
        trainerState.onDelete(() => (applied = undefined));
        trainerConfig.onInsert((_ctx, value) => (target = value.targetUpdates));
        trainerConfig.onUpdate((_ctx, _old, value) => (target = value.targetUpdates));
        trainerConfig.onDelete(() => (target = undefined));
        conn
          .subscriptionBuilder()
          .onApplied(() => {
            connection = conn;
            error = "";
            target = trainerConfig.iter().next().value?.targetUpdates;
            applied = trainerState.iter().next().value;
            receive(trainerTelemetry.iter().next().value);
          })
          .onError((ctx) => fail(ctx.event))
          .subscribe([
            "SELECT * FROM trainer_telemetry",
            "SELECT * FROM trainer_state",
            "SELECT * FROM trainer_config",
          ]);
      })
      .onConnectError((_ctx, e) => fail(e))
      .onDisconnect((_ctx, e) => fail(e))
      .build();

    function leave(event: PageTransitionEvent) {
      if (!event.persisted) client.disconnect();
    }
    window.addEventListener("pagehide", leave);
    return () => {
      window.removeEventListener("pagehide", leave);
      observer.disconnect();
      if (frame !== undefined) cancelAnimationFrame(frame);
      client.disconnect();
      for (const element of charts) Plotly.purge(element);
    };
  });

  async function setTarget(targetUpdates: bigint) {
    if (!ready || !connection) return;
    if (targetUpdates < 0n || (1n << 64n) - 1n < targetUpdates) {
      message = "Target is outside the unsigned 64-bit range.";
      return;
    }
    submitting = true;
    try {
      await connection.reducers.setTarget({ targetUpdates });
      message = "Target accepted: " + fmt(targetUpdates);
    } catch (e) {
      console.error("Cannot set training target", e);
      message = String(e);
    } finally {
      submitting = false;
    }
  }

  function submit(event: SubmitEvent) {
    event.preventDefault();
    if (row && /^[0-9]+$/.test(input)) void setTarget(row.completedUpdates + BigInt(input));
  }
</script>

<main id="training" hidden={!visible}>
  <header>
    <div>
      <h1>Cerberus</h1>
      <p id="env">Live training monitor</p>
    </div>
    <div>
      <div id="health">{health}</div>
      <p id="timing">
        {#if renderDuration === undefined && !row}
          Waiting for telemetry timing…
        {:else}
          DB report Δ {ms(reportInterval)} · WS arrival Δ {ms(arrivalInterval)} · chart Δ {ms(paintInterval)} ·
          chart render {ms(renderDuration)}
        {/if}
      </p>
    </div>
  </header>
  <section class="cards">
    <div class="card">
      <div class="label">Completed updates</div>
      <div class="value" id="updates">{fmt(row?.completedUpdates)}</div>
      <div class="sub" id="target">
        {#if row}
          Target {fmt(applied?.targetUpdates)} · {fmt(row.submittedUpdates - row.completedUpdates)} pending
        {:else}
          Target —
        {/if}
      </div>
      <div class="track"><div id="progress" style:width={progress + "%"}></div></div>
    </div>
    <div class="card">
      <div class="label">Optimizer throughput</div>
      <div class="value" id="speed">{fmt(row?.rate)}</div>
      <div class="sub">updates / second</div>
    </div>
    <div class="card">
      <div class="label">Replay</div>
      <div class="value" id="replay">{fmt(row?.replaySize)}</div>
      <div class="sub">valid edges</div>
    </div>
    <div class="card">
      <div class="label">Bellman residual loss</div>
      <div class="value" id="loss">{row?.loss == null ? "—" : row.loss.toPrecision(4)}</div>
      <div class="sub">latest reported chunk</div>
    </div>
  </section>
  <section class="panel">
    <h2>Training control</h2>
    <p id="configured">Configured target {fmt(target)} · remaining {fmt(remaining)}</p>
    <p id="active-settings">
      {#if applied}
        {applied.optimizer} · lr {applied.lr} · γ {applied.gamma} · batch {applied.batchSize} · TD {applied.temporalSize}
        · scan {applied.updateChunk} · capacity {fmt(applied.replayCapacity)}
      {:else}
        Applied settings —
      {/if}
    </p>
    <form id="control" onsubmit={submit}>
      <label
        >Remaining updates (from latest completed count)<input
          id="remaining-input"
          type="text"
          inputmode="numeric"
          pattern="[0-9]+"
          required
          bind:value={input}
          disabled={!ready || !row}
        /></label
      >
      <button id="apply" type="submit" disabled={!ready || !row}>Set remaining</button>
      <button id="pause" type="button" disabled={!ready} onclick={() => setTarget(0n)}>Pause</button>
      <a id="download" href={download}>Download policy (.npz)</a>
    </form>
    <p id="control-message" role="status">{message}</p>
  </section>
  <section class="grid">
    <div class="panel">
      <h2>Training loss</h2>
      <div id="loss-chart" class="chart" bind:this={lossChart}></div>
    </div>
    <div class="panel">
      <h2>Optimizer throughput</h2>
      <div id="speed-chart" class="chart" bind:this={speedChart}></div>
    </div>
    <div class="panel wide">
      <h2>Replay occupancy</h2>
      <div id="replay-chart" class="chart" bind:this={replayChart}></div>
    </div>
  </section>
  <div id="errors">{error}</div>
  <p>History starts when this browser connects.</p>
</main>
