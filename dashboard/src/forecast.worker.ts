import {
  Chart,
  BarController,
  BarElement,
  LineController,
  LineElement,
  PointElement,
  CategoryScale,
  LinearScale,
  Tooltip,
} from "chart.js";
import { Forecast, type Move } from "./trajectory";

Chart.register(
  BarController,
  BarElement,
  LineController,
  LineElement,
  PointElement,
  CategoryScale,
  LinearScale,
  Tooltip,
);
export type PlotMessage =
  | { canvas: OffscreenCanvas }
  | { width: number; height: number; ratio: number }
  | { gamma: number; initial: number | null; moves: Move[] }
  | { move: Move }
  | { hover: number | null }
  | { zoom: [number, number] | null };

const muted = "#a4b2c7",
  gold = "#ffdb69";
const number = (value: number) => String(+value.toPrecision(6));
let series: Forecast;
let chart: Chart<"line" | "bar">;
let hover: number | null = null;
let dirty = false;
let scheduled = false;
let status: string | undefined;

function create(canvas: OffscreenCanvas) {
  const axis = { grid: { color: "#293343" }, ticks: { color: muted } };
  const title = (text: string) => ({ display: true, text, color: muted });
  // Chart.js selects BasicPlatform for OffscreenCanvas but omits it from ChartItem.
  return new Chart<"line" | "bar">(canvas as unknown as HTMLCanvasElement, {
    type: "line",
    plugins: [{ id: "pointer", beforeDraw: updateHover }],
    data: {
      labels: [],
      datasets: [
        { type: "line", data: [], borderColor: muted, borderWidth: 2, pointRadius: 0, pointHoverRadius: 0 },
        { type: "bar", data: [], backgroundColor: [] },
        {
          type: "line",
          data: [],
          showLine: false,
          pointRadius: 5,
          pointStyle: "rectRot",
          backgroundColor: gold,
          borderWidth: 0,
        },
      ],
    },
    options: {
      responsive: false,
      maintainAspectRatio: false,
      animation: false,
      events: [],
      scales: {
        x: {
          ...axis,
          type: "category",
          offset: true,
          title: title("Completed steps"),
          ticks: { ...axis.ticks, maxRotation: 0, autoSkipPadding: Chart.defaults.font.size },
        },
        y: { ...axis, type: "linear", beginAtZero: false, title: title("Forecasted return") },
      },
      plugins: {
        tooltip: {
          displayColors: false,
          animation: false,
          backgroundColor: "#242d3c",
          callbacks: {
            title: ([item]) => "Step " + item.label,
            label: ({ dataIndex: i }) => {
              const value = series.values[i]!;
              const delta = series.surprise[i];
              const lines = ["Forecast  " + number(value)];
              if (delta !== null) lines.push("Surprise  " + (0 < delta ? "+" : "") + number(delta));
              return lines;
            },
          },
        },
      },
    },
  });
}

function updateHover() {
  if (!series) return;
  const { x, y } = chart.scales;
  const i = hover === null ? -1 : (x.getValueForPixel(hover) ?? -1);
  const value = series.values[i];
  const visible = value != null && x.min <= i && i <= x.max;
  chart.tooltip!.setActiveElements(visible ? [{ datasetIndex: 0, index: i }] : [], {
    x: visible ? x.getPixelForValue(i) : 0,
    y: visible ? y.getPixelForValue(value) : 0,
  });
}

function paint() {
  scheduled = false;
  if (!series || !chart.width) return;
  if (dirty) {
    dirty = false;
    const { values, expected, overrides } = series;
    const label = series.surprise.includes(null, 1)
      ? "Live · missing estimates"
      : series.revaluation.some(Boolean)
        ? "Live · includes revaluation"
        : "Live";
    if (status !== label) {
      status = label;
      self.postMessage(label);
    }
    const [line, bars, human] = chart.data.datasets;
    chart.data.labels = values.map((_, i) => i);
    line.data = values;
    if (line.type === "line")
      line.pointRadius = values.map((_, i) => (values[i - 1] == null && values[i + 1] == null ? 2 : 0));
    bars.data = values.map((v, i) => {
      const q = expected[i];
      return v === null || q === null || q === v ? null : [q, v];
    });
    bars.backgroundColor = series.surprise.map((delta) =>
      delta !== null && delta < 0 ? "#f87171aa" : "#60e6bcaa",
    );
    human.data = Array(values.length).fill(null);
    for (const i of overrides) human.data[i] = values[i];
    chart.update("none");
  } else chart.draw();
}

self.onmessage = ({ data }: MessageEvent<PlotMessage>) => {
  if ("canvas" in data) {
    chart = create(data.canvas);
    return;
  }
  if ("width" in data) {
    chart.options.devicePixelRatio = data.ratio;
    chart.resize(data.width, data.height);
  } else if ("gamma" in data) {
    status = undefined;
    series = new Forecast(data.gamma, data.initial);
    for (const move of data.moves) series.append(move);
    delete chart.options.scales!.x!.min;
    delete chart.options.scales!.x!.max;
  } else if ("move" in data) series.append(data.move);
  else if ("hover" in data) hover = data.hover;
  else {
    const x = chart.options.scales!.x!;
    if (data.zoom) {
      const [a, b] = data.zoom.map((px) => chart.scales.x.getValueForPixel(px)!);
      if (a === b) return;
      x.min = Math.min(a, b);
      x.max = Math.max(a, b);
    } else {
      delete x.min;
      delete x.max;
    }
  }
  if (!("hover" in data)) dirty = true;
  // Only draw changed data. Multiple moves in one display frame share a paint.
  if (!scheduled) {
    scheduled = true;
    requestAnimationFrame(paint);
  }
};
