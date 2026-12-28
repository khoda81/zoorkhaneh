import { expect, test } from "bun:test";
import { dashboardEndpoints } from "./endpoints";

test("local and remote dashboards use their own host", () => {
  for (const host of ["localhost", "172.30.52.15", "[::1]", "trainer.example.org"]) {
    expect(dashboardEndpoints(new URL(`http://${host}:9000/#player`))).toEqual({
      player: `ws://${host}:8082`,
      uri: `ws://${host}:3000`,
      database: "zoorkhaneh",
      policy: `http://${host}:10155/policy`,
    });
  }
});

test("secure page uses secure service schemes", () => {
  expect(dashboardEndpoints(new URL("https://dashboard.example.org/"))).toEqual({
    player: "wss://dashboard.example.org:8082",
    uri: "wss://dashboard.example.org:3000",
    database: "zoorkhaneh",
    policy: "https://dashboard.example.org:10155/policy",
  });
});

test("query overrides all services and permits a relative policy proxy path", () => {
  const page = new URL("https://dashboard.example.org/");
  page.searchParams.set("player", "wss://player.example.org/socket");
  page.searchParams.set("uri", "wss://db.example.org:8443");
  page.searchParams.set("database", "experiment");
  page.searchParams.set("policy", "/downloads/policy");
  expect(dashboardEndpoints(page)).toEqual({
    player: "wss://player.example.org/socket",
    uri: "wss://db.example.org:8443",
    database: "experiment",
    policy: "https://dashboard.example.org/downloads/policy",
  });
});
