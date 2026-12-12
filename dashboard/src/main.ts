import Plotly from "plotly.js-basic-dist-min";
import { showPlayer } from "./player";
import { DbConnection } from "./module_bindings";
import { History, type Status } from "./history";



const params = new URLSearchParams(location.search);
const uri = params.get("uri") ?? "ws://127.0.0.1:3000";
const database = params.get("database") ?? "zoorkhaneh";
const $ = (id: string) => document.getElementById(id)!;
const fmt = (n: number | bigint | null) => n == null ? "—" : n.toLocaleString("en-US", { maximumFractionDigits: 0 });
const history = new History();
let connected = false;
let configuredTarget: bigint | undefined;
interface AppliedState {
  targetUpdates: bigint;
  lr: number;
  gamma: number;
  batchSize: bigint;
  temporalSize: bigint;
  optimizer: string;
  updateChunk: bigint;
  replayCapacity: bigint;
}
let appliedState: AppliedState | undefined;
let submitting = false;
const remainingInput = $("remaining-input") as HTMLInputElement;
const applyButton = $("apply") as HTMLButtonElement;
const pauseButton = $("pause") as HTMLButtonElement;
const download = $("download") as HTMLAnchorElement;
const policyUrl = new URL(params.get("policy") ?? "http://127.0.0.1:8080/policy", location.href);
if (policyUrl.protocol === "http:" || policyUrl.protocol === "https:") download.href = policyUrl.href;
function controls() {
  const row = history.points.at(-1);
  const ready = connected && configuredTarget !== undefined && !submitting;
  remainingInput.disabled = applyButton.disabled = !ready || !hasRow;
  pauseButton.disabled = !ready;
  const remaining = configuredTarget !== undefined && row && hasRow
    ? (configuredTarget > row.completedUpdates ? configuredTarget - row.completedUpdates : 0n) : null;
  $("configured").textContent = "Configured target " + fmt(configuredTarget ?? null) + " · remaining " + fmt(remaining);
}
function config(value: bigint | undefined) {
  configuredTarget = value;
  controls();
}
function state(value: AppliedState | undefined) {
  appliedState = value;
  $("active-settings").textContent = value
    ? `${value.optimizer} · lr ${value.lr} · γ ${value.gamma} · batch ${value.batchSize} · TD ${value.temporalSize} · scan ${value.updateChunk} · capacity ${fmt(value.replayCapacity)}`
    : "Applied settings —";
  renderCounters();
}
let hasRow = false;
let scheduled = false;
let rendering = false;
let dirty = false;
let lastArrival: number | undefined;
let lastPaint: number | undefined;
let reportInterval: number | undefined;
let arrivalInterval: number | undefined;
let paintInterval: number | undefined;
let renderDuration: number | undefined;
const ms = (n: number | undefined) => n === undefined ? "—" : Math.round(n) + " ms";
function timing() {
  $("timing").textContent = "DB report Δ " + ms(reportInterval) +
    " · WS arrival Δ " + ms(arrivalInterval) +
    " · chart Δ " + ms(paintInterval) +
    " · chart render " + ms(renderDuration);
}

function health() {
  const row = history.points.at(-1);
  $("health").textContent = !connected ? "Disconnected" : !hasRow || !row || !appliedState ? "Waiting for trainer" :
    row.completedUpdates >= appliedState.targetUpdates ? "Last report: idle · connected" : "Last report: active · connected";
  controls();
}
function fail(error: unknown) {
  connected = false;
  lastArrival = undefined;
  health();
  $("errors").textContent = String(error ?? "Connection closed");
}
function chart(id: string, x: number[], y: (number | null)[], xTitle: string, yTitle: string) {
  const axis = { gridcolor: "#34404f", zerolinecolor: "#566477", automargin: true, exponentformat: "none", autorange: true };
  return Plotly.react(id, [{
    type: "scatter", x, y, mode: "lines", connectgaps: false, line: { color: "#59d5c6", width: 1.6 },
  }], {
    height: 260, paper_bgcolor: "#1b222c", plot_bgcolor: "#1b222c",
    font: { family: "system-ui, sans-serif", color: "#a3afbf", size: 11 },
    margin: { l: 65, r: 18, t: 22, b: 45 }, uirevision: String(history.generation),
    hovermode: "closest", xaxis: { ...axis, title: { text: xTitle }, tickformat: ",.0f" },
    yaxis: { ...axis, title: { text: yTitle }, rangemode: "nonnegative" },
    annotations: y.some(Number.isFinite) ? [] : [{ text: "Waiting for data", xref: "paper", yref: "paper", x: .5, y: .5, showarrow: false }],
  }, { responsive: true, displaylogo: false });
}
function renderCounters() {
  health();
  const s = hasRow ? history.points.at(-1) : undefined;
  $("updates").textContent = fmt(s?.completedUpdates ?? null);
  $("target").textContent = s ? "Target " + fmt(appliedState?.targetUpdates ?? null) + " · " + fmt(s.submittedUpdates - s.completedUpdates) + " pending" : "Target —";
  $("speed").textContent = fmt(s?.rate ?? null);
  $("replay").textContent = fmt(s?.replaySize ?? null);
  $("loss").textContent = s?.loss == null ? "—" : s.loss.toPrecision(4);
  $("progress").style.width = (s && appliedState?.targetUpdates ? Math.min(100, Number(s.completedUpdates) / Number(appliedState.targetUpdates) * 100) : 0) + "%";
}

async function render() {
  const points = history.points;
  const elapsed = points.map(p => p.elapsed);
  await Promise.all([
    chart("loss-chart", points.map(p => Number(p.completedUpdates)), points.map(p => p.loss ?? null), "Completed updates", "Loss"),
    chart("speed-chart", elapsed, points.map(p => p.rate), "Trainer elapsed seconds", "Updates/s"),
    chart("replay-chart", elapsed, points.map(p => Number(p.replaySize)), "Elapsed seconds", "Valid edges"),
  ]);
}
// Only schedule a paint for received events. Coalesce bursts into a browser frame,
// and never overlap asynchronous Plotly renders.
function invalidate() {
  if ($("training").hidden) return;
  dirty = true;
  if (scheduled || rendering) return;
  scheduled = true;
  requestAnimationFrame(async () => {
    scheduled = false;
    dirty = false;
    rendering = true;
    const started = performance.now();
    try {
      await render();
      const now = performance.now();
      renderDuration = now - started;
      paintInterval = lastPaint === undefined ? undefined : now - lastPaint;
      lastPaint = now;
      timing();
    }
    catch (error) { $("errors").textContent = String(error); }
    finally { rendering = false; if (dirty) invalidate(); }
  });
}
function receive(row: Status) {
  hasRow = true;
  const previous = history.points.at(-1);
  const oldGeneration = history.generation;
  if (history.add(row)) {
    const now = performance.now();
    const restarted = oldGeneration !== history.generation;
    reportInterval = previous && !restarted
      ? Number(row.reportedAt.microsSinceUnixEpoch - previous.reportedAt.microsSinceUnixEpoch) / 1000 : undefined;
    arrivalInterval = lastArrival === undefined || restarted ? undefined : now - lastArrival;
    lastArrival = now;
    timing();
  }
  renderCounters();
  invalidate();
}
function applied(conn: DbConnection) {
  connected = true;
  $("errors").textContent = "";
  config(conn.db.trainerConfig.iter().next().value?.targetUpdates);
  state(conn.db.trainerState.iter().next().value);
  const row = conn.db.trainerTelemetry.iter().next().value;
  hasRow = row !== undefined;
  if (row) receive(row);
  else { renderCounters(); invalidate(); }
}

$("health").textContent = "Connecting…";
const conn = DbConnection.builder()
  .withUri(uri)
  .withDatabaseName(database)
  .withConfirmedReads(false)
  .withAutomaticReconnect()
  .onConnect(connection => {
    connection.db.trainerTelemetry.onInsert((_ctx, row) => receive(row));
    connection.db.trainerTelemetry.onUpdate((_ctx, _old, row) => receive(row));
    connection.db.trainerTelemetry.onDelete(() => { hasRow = false; renderCounters(); invalidate(); });
    connection.db.trainerState.onInsert((_ctx, row) => state(row));
    connection.db.trainerState.onUpdate((_ctx, _old, row) => state(row));
    connection.db.trainerState.onDelete(() => state(undefined));
    connection.db.trainerConfig.onInsert((_ctx, row) => config(row.targetUpdates));
    connection.db.trainerConfig.onUpdate((_ctx, _old, row) => config(row.targetUpdates));
    connection.db.trainerConfig.onDelete(() => config(undefined));
    connection.subscriptionBuilder()
      .onApplied(() => applied(connection))
      .onError(ctx => fail(ctx.event))
      .subscribe(["SELECT * FROM trainer_telemetry", "SELECT * FROM trainer_state", "SELECT * FROM trainer_config"]);
  })
  .onConnectError((_ctx, error) => fail(error))
  .onDisconnect((_ctx, error) => fail(error))
  .build();
async function setTarget(targetUpdates: bigint) {
  if (!connected || submitting || configuredTarget === undefined) return;
  if (targetUpdates < 0n || targetUpdates > (1n << 64n) - 1n) {
    $("control-message").textContent = "Target is outside the unsigned 64-bit range.";
    return;
  }
  submitting = true;
  controls();
  try {
    await conn.reducers.setTarget({ targetUpdates });
    $("control-message").textContent = "Target accepted: " + fmt(targetUpdates);
  } catch (error) {
    $("control-message").textContent = String(error);
  } finally {
    submitting = false;
    controls();
  }
}
$("control").addEventListener("submit", event => {
  event.preventDefault();
  const row = history.points.at(-1);
  if (!hasRow || !row || !/^[0-9]+$/.test(remainingInput.value)) return;
  void setTarget(row.completedUpdates + BigInt(remainingInput.value));
});
pauseButton.addEventListener("click", () => { void setTarget(0n); });
window.addEventListener("pagehide", event => {
  if (!event.persisted) { try { conn.disconnect(); } catch { /* already disconnected */ } }
});

function navigate() {
  const playing = location.hash === "#player";
  $("training").hidden = playing;
  $("player").hidden = !playing;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.getAttribute("href") === (playing ? "#player" : "#training")) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  showPlayer(playing);
  if (!playing) invalidate();
}
window.addEventListener("hashchange", navigate);
navigate();
