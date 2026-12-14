<script lang="ts">
  import { decimalTicks } from "@qbar/qbar";

  let {
    id,
    label,
    value,
    reset,
    disabled = false,
    change,
    format,
  }: {
    id: string;
    label: string;
    value: number;
    reset: () => void;
    disabled?: boolean;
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
    reset();
  }
</script>

<!-- svelte-ignore a11y_no_static_element_interactions (qbar gives its focusable shadow DOM thumb the slider role.) -->
<q-dial
  {id}
  orientation="horizontal"
  aria-label={label}
  aria-keyshortcuts="Home"
  scale={decimalTicks()}
  {track}
  {format}
  {value}
  {disabled}
  oninput={(e) => change(e.currentTarget.value!)}
  onkeydowncapture={disabled ? undefined : home}
></q-dial>
