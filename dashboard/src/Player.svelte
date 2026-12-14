<script lang="ts">
  import { onMount, untrack } from "svelte";
  import Agent from "./Agent.svelte";
  import Transport from "./Transport.svelte";
  import { episodeChart } from "./episode-chart";
  import { dashboardEndpoints } from "./endpoints";
  import { Playback, format, sessionKey, type State } from "./playback.svelte";
  import { offer } from "./video";
  import { reevaluate, type Move } from "./trajectory";

  let { visible }: { visible: boolean } = $props();

  const endpoint = dashboardEndpoints(new URL(location.href)).player;
  let video: HTMLVideoElement;
  let peer: RTCPeerConnection | undefined;
  let socket = $state.raw<WebSocket>();
  let player = $state.raw<Playback>();
  let snapshot = $derived(player?.state);
  let live = $derived(!!snapshot && snapshot.playback !== "paused");
  let name = $state("Player");
  let disconnected = $state("");
  let canvas: HTMLCanvasElement;
  let chart: HTMLCanvasElement;
  let frame = $state.raw<{ ratio: number; details: string; timing: string }>();
  let renderMs = $state<number>();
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
    if (live) return "Live";
    if (!snapshot.done) return player?.video === "connecting" ? "Connecting video…" : "";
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
    if (reset) moves = state.history ?? [];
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

  async function streaming(session: Playback, ws: WebSocket) {
    if (!window.RTCPeerConnection) {
      session.video = "unavailable";
      return;
    }
    const rtc = new RTCPeerConnection({ iceServers: session.info.iceServers });
    peer = rtc;
    rtc.ontrack = (e) => {
      if (peer === rtc) video.srcObject = new MediaStream([e.track]);
    };
    rtc.onconnectionstatechange = () => {
      if (peer !== rtc) return;
      if (rtc.connectionState === "connected") session.video = "ready";
      else if (["closed", "failed", "disconnected"].includes(rtc.connectionState)) {
        session.video = "unavailable";
        session.pause();
      }
    };
    await offer(rtc, ws);
  }

  async function receive(ws: WebSocket, data: ArrayBuffer | string) {
    if (socket !== ws) return;
    if (typeof data === "string") {
      const message = JSON.parse(data);
      if (message.op === "answer") {
        await peer?.setRemoteDescription({ type: "answer", sdp: message.sdp }).catch((err) => {
          console.warn("Cannot start video", err);
          if (player && ws === socket) player.video = "unavailable";
        });
        return;
      }
      if (message.op !== "welcome") throw Error("Unexpected player message");
      player = new Playback(ws, message, () => visible);
      name = player.info.env;
      streaming(player, ws).catch((err) => {
        console.warn("Cannot start video", err);
        if (player && ws === socket) player.video = "unavailable";
      });
      return;
    }

    const session = player;
    if (!session) throw Error("Unexpected player response");
    const length = new DataView(data).getUint32(0, true);
    const state: State = JSON.parse(decoder.decode(new Uint8Array(data, 4, length)));
    // The WebSocket still and state replace video together after pausing.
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
      const elapsed = state.ack ? ` · ${(performance.now() - session.sent).toFixed(1)} ms round trip` : "";
      const inference = format(inferMs === null ? null : +inferMs.toFixed(2));
      frame = {
        ratio: canvas.width / canvas.height,
        details: `Render ${renderMs.toFixed(2)} ms · JPEG ${encodeMs.toFixed(2)} ms`,
        timing: `${inference} ms inference${elapsed} · ${Math.ceil(data.byteLength / 1024)} KiB`,
      };
    }

    if (state.renderMs !== undefined) renderMs = state.renderMs;
    updateHistory(session, state);
    session.receive(state);
  }

  function connect() {
    const ws = new WebSocket(endpoint);
    socket = ws;
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      let token = null;
      try {
        token = sessionStorage.getItem(sessionKey(ws.url));
      } catch (e) {
        // Private browsing may disable storage.
        console.warn("Cannot restore player session token", e);
      }
      ws.send(JSON.stringify({ op: "attach", token }));
    };
    // Preserve wire order across asynchronous JPEG decoding and signaling.
    let received = Promise.resolve();
    ws.onmessage = (e) => {
      received = received
        .then(() => receive(ws, e.data))
        .catch((err) => {
          console.error(err);
          ws.close(4000, "Unable to render the player response");
        });
    };
    ws.onerror = (e) => console.error("Player WebSocket failed", ws.url, e);
    ws.onclose = (e) => {
      if (socket !== ws) return;
      if (!e.wasClean) console.warn("Player WebSocket closed", ws.url, e.code, e.reason);
      player?.cancel();
      peer?.close();
      peer = undefined;
      video.srcObject = null;
      socket = undefined;
      player = undefined;
      disconnected = e.reason || `Disconnected from ${ws.url} (code ${e.code})`;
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
    });
  });

  onMount(() => {
    const listeners = new AbortController();
    const { signal } = listeners;
    window.addEventListener("keydown", (e) => player?.keydown(e), { signal });
    window.addEventListener("keyup", (e) => player?.keyup(e), { signal });
    window.addEventListener("blur", () => player?.clearInput(player.prefs.pauseBlur), { signal });
    window.addEventListener("click", blurButton, { signal });
    window.addEventListener("pagehide", () => socket?.close(), { signal });
    document.addEventListener("visibilitychange", visibility, { signal });
    return () => {
      listeners.abort();
      player?.cancel();
      peer?.close();
      socket?.close();
      socket = undefined;
      graph?.destroy();
    };
  });

  function visibility() {
    if (document.hidden) player?.clearInput();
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
    <span
      class="meta"
      id="player-timing"
      title={live ? "Video may lag the latest simulation state" : frame?.details}
    >
      {#if live && player && snapshot}
        {format(snapshot.inferMs === null ? null : +snapshot.inferMs.toFixed(2))} ms inference · WebRTC · {format(
          player.prefs.videoFps,
        )} FPS target
      {:else}
        {frame?.timing ?? ""}
      {/if}
    </span>
    <button id="connect" onclick={() => (socket ? socket.close() : connect())}
      >{socket ? "Disconnect" : "Connect"}</button
    >
  </header>
  <div id="offline" class="pad" hidden={!!socket}>
    <h2>Start a local player</h2>
    <p>Run this from the repository, then connect.</p>
    <code>uv run --extra human python -m scripts.play</code>
  </div>
  <div id="session" hidden={!snapshot} style:--frame-ratio={frame?.ratio}>
    <div class="layout">
      <section class="viewer" aria-label="Episode playback">
        <canvas
          hidden={live}
          aria-label="Paused environment"
          id="frame"
          width="600"
          height="400"
          bind:this={canvas}
        ></canvas>
        <video
          hidden={!live}
          aria-label="Live environment"
          id="video"
          muted
          autoplay
          playsinline
          bind:this={video}
        ></video>
        {#if player && snapshot}
          {#if snapshot.limit != null}
            <progress id="episode-progress" aria-label="Episode progress" max={snapshot.limit} value={snapshot.step}
            ></progress>
          {/if}
          <div class="viewer-controls pad">
            <Transport {player} {snapshot} {renderMs} />
          </div>
        {/if}
      </section>
      {#if player && snapshot}
        <Agent {player} {snapshot} {last} />
      {/if}
    </div>
    <!-- TODO: Why is this error randomly inserted here? Was there no better place for it? -->
    <div id="player-error" role="alert">
      {#if player?.video === "unavailable"}
        Video unavailable. Reconnect for live play, or step with Enter or an action key.
      {/if}
      {snapshot?.error ?? (snapshot?.recorder.startsWith("error:") ? snapshot.recorder : "")}
    </div>
    <section class="history pad" aria-label="Episode history">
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
              aria-pressed={player.prefs.remember}
              title={player.info.observationBytes + " bytes per observation · applies on reset"}
              onclick={() => player?.change({ remember: !player.prefs.remember })}>Keep from reset</button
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
