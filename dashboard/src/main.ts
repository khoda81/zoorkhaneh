import { DbConnection } from "./module_bindings";
import { History, type Status } from "./history";

declare const Plotly: { react(id: string, traces: unknown[], layout: object, config: object): Promise<unknown> };

const params = new URLSearchParams(location.search);
const uri = params.get("uri") ?? "ws://127.0.0.1:3000";
const database = params.get("database") ?? "zoorkhaneh";
const $ = (id: string) => document.getElementById(id)!;
const fmt = (n: number | bigint | null) => n == null ? "—" : n.toLocaleString("en-US", { maximumFractionDigits: 0 });
const history = new History();
let connected = false;
let hasRow = false;
let scheduled = false;
let rendering = false;
let dirty = false;

function health() {
  const row = history.points.at(-1);
  $("health").textContent = !connected ? "Disconnected" : !hasRow || !row ? "Waiting for trainer" :
    row.completedUpdates >= row.targetUpdates ? "Trainer idle · live" : "Trainer active · live";
}
function fail(error: unknown) {
  connected = false;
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
async function render() {
  health();
  const s = hasRow ? history.points.at(-1) : undefined;
  $("updates").textContent = fmt(s?.completedUpdates ?? null);
  $("target").textContent = s ? "Target " + fmt(s.targetUpdates) + " · " + fmt(s.submittedUpdates - s.completedUpdates) + " pending" : "Target —";
  $("speed").textContent = fmt(s?.rate ?? null);
  $("replay").textContent = fmt(s?.replaySize ?? null);
  $("loss").textContent = s?.loss == null ? "—" : s.loss.toPrecision(4);
  $("progress").style.width = (s?.targetUpdates ? Math.min(100, Number(s.completedUpdates) / Number(s.targetUpdates) * 100) : 0) + "%";
  const points = history.points;
  const elapsed = points.map(p => p.elapsed);
  await Promise.all([
    chart("loss-chart", points.map(p => Number(p.completedUpdates)), points.map(p => p.loss ?? null), "Completed updates", "Loss"),
    chart("speed-chart", elapsed, points.map(p => p.rate), "Elapsed seconds", "Updates/s"),
    chart("replay-chart", elapsed, points.map(p => Number(p.replaySize)), "Elapsed seconds", "Valid edges"),
  ]);
}
// Only schedule a paint for received events. Coalesce bursts into a browser frame,
// and never overlap asynchronous Plotly renders.
function invalidate() {
  dirty = true;
  if (scheduled || rendering) return;
  scheduled = true;
  requestAnimationFrame(async () => {
    scheduled = false;
    dirty = false;
    rendering = true;
    try { await render(); }
    catch (error) { $("errors").textContent = String(error); }
    finally { rendering = false; if (dirty) invalidate(); }
  });
}
function receive(row: Status) {
  hasRow = true;
  history.add(row);
  invalidate();
}
function applied(conn: DbConnection) {
  connected = true;
  $("errors").textContent = "";
  const row = conn.db.trainerStatus.iter().next().value;
  hasRow = row !== undefined;
  if (row) receive(row);
  else invalidate();
}

$("health").textContent = "Connecting…";
const conn = DbConnection.builder()
  .withUri(uri)
  .withDatabaseName(database)
  .withConfirmedReads(false)
  .withAutomaticReconnect()
  .onConnect(connection => {
    connection.db.trainerStatus.onInsert((_ctx, row) => receive(row));
    connection.db.trainerStatus.onUpdate((_ctx, _old, row) => receive(row));
    connection.db.trainerStatus.onDelete(() => { hasRow = false; invalidate(); });
    connection.subscriptionBuilder()
      .onApplied(() => applied(connection))
      .onError(ctx => fail(ctx.event))
      .subscribe("SELECT * FROM trainer_status");
  })
  .onConnectError((_ctx, error) => fail(error))
  .onDisconnect((_ctx, error) => fail(error))
  .build();
window.addEventListener("pagehide", event => { if (!event.persisted) conn.disconnect(); });
