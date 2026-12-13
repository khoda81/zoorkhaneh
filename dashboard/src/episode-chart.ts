// Bun's dev server chooses the loader by extension when a rebuilt worker changes.
import workerCode from "../dist/forecast.worker.txt";
import type { PlotMessage } from "./forecast.worker";
import type { Move } from "./trajectory";

export function episodeChart(canvas: HTMLCanvasElement, onStatus: (status: string) => void) {
  const url = URL.createObjectURL(new Blob([workerCode], { type: "text/javascript" }));
  const worker = new Worker(url);
  URL.revokeObjectURL(url);
  worker.onmessage = ({ data }: MessageEvent<string>) => onStatus(data);
  const surface = canvas.transferControlToOffscreen();
  worker.postMessage({ canvas: surface }, [surface]);
  const send = (data: PlotMessage) => worker.postMessage(data);
  const observer = new ResizeObserver(([entry]) => {
    const { width, height } = entry.contentRect;
    if (width && height) send({ width, height, ratio: window.devicePixelRatio });
  });
  observer.observe(canvas);

  let start: number | undefined;
  canvas.onpointermove = (e) => send({ hover: e.offsetX });
  canvas.onpointerleave = () => send({ hover: null });
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    start = e.offsetX;
  };
  canvas.onpointerup = (e) => {
    if (start !== undefined) send({ zoom: [start, e.offsetX] });
    start = undefined;
  };
  canvas.onpointercancel = () => {
    start = undefined;
  };
  canvas.ondblclick = () => send({ zoom: null });

  return {
    destroy() {
      observer.disconnect();
      worker.terminate();
    },
    replace: (gamma: number, initial: number | null, moves: Move[]) => send({ gamma, initial, moves }),
    append: (move: Move) => send({ move }),
  };
}
