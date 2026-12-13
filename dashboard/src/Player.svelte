<script lang="ts">
  import { onMount, untrack } from "svelte";
  import Agent from "./Agent.svelte";
  import Transport from "./Transport.svelte";
  import { episodeChart } from "./episode-chart";
  import { Playback, format, type State } from "./playback.svelte";
  import { reevaluate, type Move } from "./trajectory";

  let { visible }: { visible: boolean } = $props();

  const options = $state({ pauseBlur: false, autoReset: true, preview: true });
  let socket = $state.raw<WebSocket>();
  let player = $state.raw<Playback>();
  let snapshot = $derived(player?.state);
  let name = $state("Player");
  let disconnected = $state("");
  let canvas: HTMLCanvasElement;
  let chart: HTMLCanvasElement;
  let frame = $state.raw<{ ratio: number; renderMs: number; details: string; timing: string }>();
  const decoder = new TextDecoder();

  // Keep the trajectory as plain objects for structured cloning to the worker.
  let moves: Move[] = [];
  let last = $derived(snapshot ? moves.at(-1) : undefined);
  let review = $state.raw<Move[]>();
  let graph: ReturnType<typeof episodeChart> | undefined;
  let analysis = $state("");
  let status = $derived.by(() => {
    if (!socket) return disconnected;
    if (!snapshot) return "Connecting…";
    if (!snapshot.done) return "";
    return last?.terminated ? "Terminal" : "Truncated";
  });

  function initialForecast(state?: State) {
    return state?.q?.length ? Math.max(...state.q) : null;
  }

  function replacePlot(session: Playback, state: State) {
    graph ??= episodeChart(chart, (text) => (analysis = text));
    graph.replace(session.info.gamma, initialForecast(state), review ?? moves);
  }

  function updateHistory(session: Playback, state: State) {
    const previous = session.state;
    const reset = !previous || state.episode !== previous.episode;
    const latentChanged =
      previous && (state.mode !== previous.mode || state.z.some((v, i) => previous.z[i] !== v));
    const initialChanged = !state.step && initialForecast(previous) !== initialForecast(state);
    if (reset) moves = [];
    if (reset || initialChanged || (review && (latentChanged || state.move))) {
      review = undefined;
      replacePlot(session, state);
    }
    if (state.move) {
      moves.push(state.move);
      graph!.append(state.move);
    }
    if (state.review) {
      review = reevaluate(moves, state.review, state.version, state.z);
      replacePlot(session, state);
    }
  }

  function toggleReview() {
    if (!player || !snapshot) return;
    if (review) {
      review = undefined;
      replacePlot(player, snapshot);
    } else player.send({ op: "review" });
  }

  async function receive(ws: WebSocket, data: ArrayBuffer | string) {
    if (socket !== ws) return;
    if (typeof data === "string") {
      player = new Playback(ws, JSON.parse(data), options, () => visible);
      name = player.info.env;
      return;
    }

    const session = player;
    if (!session || session.sent === undefined) throw Error("Unexpected player response");
    const length = new DataView(data).getUint32(0, true);
    const state: State = JSON.parse(decoder.decode(new Uint8Array(data, 4, length)));
    // Policy and control responses have no new video frame.
    if (length + 4 < data.byteLength) {
      const { renderMs, encodeMs, inferMs } = state;
      if (renderMs === undefined || encodeMs === undefined) throw Error("Missing frame timing");
      const bitmap = await createImageBitmap(
        new Blob([new Uint8Array(data, 4 + length)], { type: "image/jpeg" }),
      );
      try {
        if (socket !== ws) return;
        if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
          canvas.width = bitmap.width;
          canvas.height = bitmap.height;
        }
        canvas.getContext("2d", { alpha: false })!.drawImage(bitmap, 0, 0);
      } finally {
        bitmap.close();
      }
      const elapsed = performance.now() - session.sent;
      const inference = format(inferMs === null ? null : +inferMs.toFixed(2));
      frame = {
        ratio: canvas.width / canvas.height,
        renderMs,
        details: `Render ${renderMs.toFixed(2)} ms · JPEG ${encodeMs.toFixed(2)} ms`,
        timing: `${inference} ms inference · ${elapsed.toFixed(1)} ms round trip · ${Math.ceil(data.byteLength / 1024)} KiB`,
      };
    }

    updateHistory(session, state);
    session.receive(state);
  }

  function connect() {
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
      player?.cancel();
      socket = undefined;
      player = undefined;
      disconnected = e.reason || "Disconnected";
      frame = undefined;
    };
  }

  // Only navigation should initiate a connection. A closed socket waits
  // for an explicit reconnect or another visit to the Player tab.
  $effect(() => {
    const active = visible;
    untrack(() => {
      if (!active) player?.clearInput();
      else if (!socket) connect();
      else player?.schedule();
    });
  });

  onMount(() => {
    const listeners = new AbortController();
    const { signal } = listeners;
    window.addEventListener("keydown", (e) => player?.keydown(e), { signal });
    window.addEventListener("keyup", (e) => player?.keyup(e), { signal });
    window.addEventListener("blur", () => player?.clearInput(options.pauseBlur), { signal });
    window.addEventListener("click", blurButton, { signal });
    window.addEventListener("pagehide", () => socket?.close(), { signal });
    document.addEventListener("visibilitychange", visibility, { signal });
    return () => {
      listeners.abort();
      player?.cancel();
      socket?.close();
      socket = undefined;
      graph?.destroy();
    };
  });

  function visibility() {
    if (document.hidden) player?.clearInput(options.pauseBlur);
    else player?.schedule();
  }

  // A mouse click shouldn't arm a button for the next Enter or Space shortcut.
  function blurButton(e: MouseEvent) {
    if (e.detail && e.target instanceof Element)
      e.target.closest<HTMLButtonElement>("#player button")?.blur();
  }
</script>

<main id="player" hidden={!visible}>
  <header>
    <div class="brand">
      <span id="game" title={name}>{name.split(":").at(-1)}</span>
      <span id="status" class="meta" role="status">{status}</span>
    </div>
    <span class="meta" id="player-timing" title={frame?.details}>{frame?.timing ?? ""}</span>
    <button id="connect" onclick={() => (socket ? socket.close() : connect())}
      >{socket ? "Disconnect" : "Connect"}</button
    >
  </header>
  <div id="offline" class="pad" hidden={!!socket}>
    <h2>Start a local player</h2>
    <p>Run this from the repository, then connect.</p>
    <code>uv run --extra human python -m scripts.play --render-mode paused</code>
    <p>For older policies, add <code>--gamma</code> with the training discount.</p>
  </div>
  <div id="session" hidden={!snapshot} style:--frame-ratio={frame?.ratio}>
    <div class="layout">
      <section class="viewer" aria-label="Episode playback">
        <canvas aria-label="Live environment" id="frame" width="600" height="400" bind:this={canvas}></canvas>
        {#if player && snapshot}
          <Transport {player} {snapshot} renderMs={frame?.renderMs} />
        {/if}
      </section>
      {#if player && snapshot}
        <Agent {player} {snapshot} {last} />
      {/if}
    </div>
    <div id="player-error" role="alert">
      {snapshot?.error ?? (snapshot?.recorder.startsWith("error:") ? snapshot.recorder : "")}
    </div>
    <section class="history" aria-label="Episode history">
      <div class="history-head">
        <div>
          <h2>Episode history</h2>
          <span class="meta" id="analysis">{review ? "Re-evaluated · v" + review[0].version : analysis}</span>
        </div>
        <div class="legend">
          <span><i class="line"></i> Forecast</span>
          <span><i class="surprise positive"></i> Positive surprise</span>
          <span><i class="surprise negative"></i> Negative surprise</span>
          <span><i class="override-band"></i> Override</span>
        </div>
        {#if player && snapshot}
          <div class="flex review">
            <button
              class="toggle"
              id="remember"
              aria-pressed={player.remember}
              title={player.info.observationBytes + " bytes per observation · applies on reset"}
              onclick={() => (player!.remember = !player!.remember)}>Keep from reset</button
            >
            <button
              id="review"
              disabled={!snapshot.retained || !last || player.mode !== "paused"}
              title={snapshot.retained
                ? "Re-evaluate using the current policy and z"
                : "Enable Keep from reset, then reset"}
              onclick={toggleReview}>{review ? "Back to live" : "Re-evaluate"}</button
            >
          </div>
        {/if}
      </div>
      <canvas
        id="graph"
        aria-label="Forecasted discounted episode return, signed TD surprises and override periods"
        bind:this={chart}
      ></canvas>
    </section>
  </div>
</main>
