import index from "./index.html";

const hostname = process.env.ZOORKHANEH_DASHBOARD_HOST ?? "127.0.0.1";
const port = Number(process.env.ZOORKHANEH_DASHBOARD_PORT ?? "8090");
if (!hostname.trim() || !Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error("Invalid dashboard bind configuration: expected a host and port 1-65535");
}

const server = Bun.serve({
  hostname,
  port,
  routes: { "/": index },
  development: { hmr: true },
});

console.info("Dashboard listening on", server.url.href);
