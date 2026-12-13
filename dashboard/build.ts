import { SveltePlugin } from "bun-plugin-svelte";

await Bun.build({
  entrypoints: ["./index.html"],
  outdir: "./dist",
  minify: true,
  plugins: [SveltePlugin()],
});
