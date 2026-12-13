<script lang="ts">
  import { decimalTicks } from "@qbar/qbar";

  let {
    id,
    label,
    title,
    value,
    reset,
    change,
    format,
  }: {
    id: string;
    label: string;
    title: string;
    value: number;
    reset: number;
    change: (value: number) => void;
    format?: (value: number) => string;
  } = $props();

  // Exponential track with the selection as median and finite drag endpoints.
  const track = (median: number) => (p: number) =>
    Math.max(Number.MIN_VALUE, Math.min(Number.MAX_VALUE, median * (-Math.log1p(-p) / Math.LN2)));

  function home(e: KeyboardEvent) {
    if (e.key !== "Home") return;
    e.preventDefault();
    e.stopPropagation();
    change(reset);
  }
</script>

<!-- svelte-ignore a11y_no_static_element_interactions (qbar gives its focusable shadow DOM thumb the slider role.) -->
<q-dial
  {id}
  orientation="horizontal"
  aria-label={label}
  aria-keyshortcuts="Home"
  {title}
  scale={decimalTicks()}
  {track}
  {format}
  {value}
  oninput={(e) => change(e.currentTarget.value!)}
  ondblclick={() => change(reset)}
  onkeydowncapture={home}
></q-dial>
