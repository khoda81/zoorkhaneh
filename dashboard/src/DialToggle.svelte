<script lang="ts">
  import { tick, type Snippet } from "svelte";

  let {
    class: className,
    label,
    hint,
    enabled,
    change,
    children,
  }: {
    class: string;
    label: string;
    hint: string;
    enabled: boolean;
    change: (enabled: boolean) => void;
    children: Snippet<[disabled: boolean]>;
  } = $props();

  function toggle() {
    change(!enabled);
  }

  async function keydown(e: KeyboardEvent & { currentTarget: HTMLDivElement }) {
    if (e.key !== " " && e.key !== "Enter") return;
    e.preventDefault();
    if (e.repeat) return;
    const control = e.currentTarget;
    toggle();
    // The disabled dial leaves the tab order. Keep focus on the active control.
    await tick();
    if (enabled) control.querySelector<HTMLElement>("q-dial")!.focus();
    else control.focus();
  }
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex (Only the button gets a tab stop, never the group.) -->
<div
  class={className}
  role={enabled ? "group" : "button"}
  tabindex={enabled ? undefined : 0}
  aria-label={enabled ? label : "Enable " + label}
  aria-keyshortcuts="Space Enter"
  title={enabled
    ? label + " · " + hint + " · Double-click or press Space to disable"
    : label + " off · Double-click or press Space to enable"}
  ondblclick={toggle}
  onkeydown={keydown}
>
  {@render children(!enabled)}
</div>
