/** Defaults follow the browser-visible host; explicit query overrides support split hosts and proxies. */
export function dashboardEndpoints(page: URL) {
  const secure = page.protocol === "https:";
  const http = secure ? "https" : "http";
  const ws = secure ? "wss" : "ws";
  const host = page.hostname; // URL.hostname preserves IPv6 brackets.
  const params = page.searchParams;
  const defaultPolicy = `${http}://${host}:10155/policy`;
  const policy = new URL(params.get("policy") ?? defaultPolicy, page);
  return {
    player: params.get("player") ?? `${ws}://${host}:8082`,
    uri: params.get("uri") ?? `${ws}://${host}:3000`,
    database: params.get("database") ?? "zoorkhaneh",
    policy: ["http:", "https:"].includes(policy.protocol) ? policy.href : defaultPolicy,
  };
}
