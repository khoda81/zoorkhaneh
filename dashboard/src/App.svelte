<script lang="ts">
  import { onMount } from "svelte";
  import { on } from "svelte/events";
  import Training from "./Training.svelte";
  import Player from "./Player.svelte";

  let playing = $state(location.hash === "#player");
  onMount(() => on(window, "hashchange", () => (playing = location.hash === "#player")));
</script>

<nav aria-label="Dashboard">
  <a href="#training" aria-current={playing ? undefined : "page"}>Training</a>
  <a href="#player" aria-current={playing ? "page" : undefined}>Player</a>
</nav>
<!-- Keep both sessions alive across tab changes. -->
<Training visible={!playing} />
<Player visible={playing} />
